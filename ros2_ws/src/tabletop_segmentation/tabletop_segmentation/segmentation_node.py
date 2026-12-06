from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, qos_profile_sensor_data, QoSProfile,
                       ReliabilityPolicy)
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image

from tabletop_segmentation.preprocess import preprocess, preprocess_pil
from tabletop_segmentation.trt_engine import Engine

# Best effort like the camera, but keep only the newest frame: if inference
# falls behind, old frames are dropped instead of queuing up.
LATEST_FRAME_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# Inferences on a dummy input at startup, before the first camera frame.
WARMUP_RUNS = 10
# Frames left out of the timing stats, so first-call costs outside inference
# (cv_bridge, resize, argmax, JPEG encoding) and the first message transport
# don't skew them. Their worst case is logged once instead. A minimum: with
# the overlay on, skipping extends to the first overlay frame.
SKIP_FRAMES = 10

# One BGR colour per class: pet, background, border.
PALETTE = np.array([[0, 200, 0], [0, 0, 0], [0, 200, 255]], dtype=np.uint8)


def make_overlay(frame: np.ndarray, classes: np.ndarray,
                 alpha: float = 0.5) -> np.ndarray:
    """Colour the classes, scale to the frame's size, blend onto the frame."""
    colours = PALETTE[classes]                      # S×S class ids -> S×S×3 BGR
    height, width = frame.shape[:2]
    colours = cv2.resize(colours, (width, height),  # dsize is (w, h)
                         interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(frame, 1 - alpha, colours, alpha, 0)


class SegmentationNode(Node):
    def __init__(self):
        super().__init__('segmentation_node')

        self.declare_parameter('engine_path', '')
        self.declare_parameter('input_name', 'image')
        self.declare_parameter('output_name', 'logits')
        self.declare_parameter('resize_method', 'pil')
        self.declare_parameter('publish_overlay', False)
        self.declare_parameter('overlay_every_n', 3)
        self.declare_parameter('overlay_jpeg_quality', 80)

        # Read and check every parameter before opening the engine, so a bad
        # value fails fast instead of leaving the engine open.
        engine_path = Path(self.get_parameter('engine_path').value).expanduser()
        if not engine_path.is_file():
            raise RuntimeError(f"engine_path is not a file: '{engine_path}'")
        method = self.get_parameter('resize_method').value
        self.preprocess = self.make_preprocess(method)  # uses self.size lazily
        self.publish_overlay = self.get_parameter('publish_overlay').value
        self.overlay_every_n = self.get_parameter('overlay_every_n').value
        self.jpeg_quality = self.get_parameter('overlay_jpeg_quality').value
        if self.overlay_every_n < 1:
            raise RuntimeError(
                f'overlay_every_n must be >= 1, got {self.overlay_every_n}')
        if not 1 <= self.jpeg_quality <= 100:
            raise RuntimeError(
                f'overlay_jpeg_quality must be 1-100, got {self.jpeg_quality}')

        self.engine = Engine(engine_path,
                             self.get_parameter('input_name').value,
                             self.get_parameter('output_name').value)

        try:
            # Take the input size from the engine, so the two can't disagree.
            _, _, height, width = self.engine.shapes[self.engine.input_name]
            if height != width:
                raise RuntimeError(
                    f'expected a square input, engine has {height}×{width}')
            self.size = height

            # Pay the one-time costs (lazy CUDA module loading and other
            # first-call costs) here, not on the first frames. This does not
            # keep the GPU clock up: with dynamic clocks the governor lowers
            # it again as soon as the GPU goes idle.
            dummy = np.zeros(self.engine.shapes[self.engine.input_name],
                             dtype=np.float32)
            for _ in range(WARMUP_RUNS):
                self.engine.run(dummy)
        except Exception:
            self.engine.close()
            raise

        self.bridge = CvBridge()
        self.mask_pub = self.create_publisher(
            Image, 'mask', qos_profile_sensor_data)
        self.overlay_pub = (
            self.create_publisher(CompressedImage, 'overlay/compressed',
                                  qos_profile_sensor_data)
            if self.publish_overlay else None)
        self.subscription = self.create_subscription(
            Image, 'image', self.on_image, LATEST_FRAME_QOS)

        overlay = (f'every {self.overlay_every_n} frames, '
                   f'JPEG quality {self.jpeg_quality}'
                   if self.publish_overlay else 'off')
        self.get_logger().info(
            f'engine {engine_path.name}, input {self.size}×{self.size}, '
            f'resize {method}, overlay {overlay}, warm-up {WARMUP_RUNS} runs')

        self.stats = {}
        self.frames = 0           # frames since the last report, for the Hz figure
        self.last_report = self.get_clock().now()
        self.overlay_counter = 0  # never reset: picks every n-th frame for the overlay
        # The first overlay is on frame overlay_every_n; skip at least up to
        # it, so the JPEG encoder's first-call cost stays out of the stats.
        self.startup_frames = (max(SKIP_FRAMES, self.overlay_every_n)
                               if self.publish_overlay else SKIP_FRAMES)
        self.frames_to_skip = self.startup_frames
        self.startup_max = {}     # worst case per stage over the skipped frames

    def make_preprocess(self, method: str):
        if method == 'pil':
            return lambda bgr: preprocess_pil(bgr, self.size)
        if method == 'area':
            return lambda bgr: preprocess(bgr, self.size, cv2.INTER_AREA)
        if method == 'linear':
            return lambda bgr: preprocess(bgr, self.size, cv2.INTER_LINEAR)
        raise RuntimeError(
            f"unknown resize_method '{method}', expected pil, area or linear")

    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        t1 = time.perf_counter()
        x = self.preprocess(frame)
        t2 = time.perf_counter()
        logits = self.engine.run(x)
        t3 = time.perf_counter()

        classes = logits[0].argmax(axis=0).astype(np.uint8)
        mask_msg = self.bridge.cv2_to_imgmsg(classes, encoding='mono8')
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)
        t4 = time.perf_counter()
        age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds / 1e9
        timings = {'convert': t1 - t0, 'preprocess': t2 - t1,
                   'inference': t3 - t2, 'mask': t4 - t3, 'age': age}

        self.overlay_counter += 1
        if (self.overlay_pub is not None
                and self.overlay_counter % self.overlay_every_n == 0):
            t5 = time.perf_counter()
            self.publish_overlay_jpeg(frame, classes, msg.header)
            timings['overlay'] = time.perf_counter() - t5

        self.record(**timings)

    def publish_overlay_jpeg(self, frame, classes, header):
        """Colour the classes onto the frame, encode as JPEG, publish."""
        overlay = make_overlay(frame, classes)
        ok, buffer = cv2.imencode('.jpg', overlay,
                                  [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            self.get_logger().warn('JPEG encoding of the overlay failed',
                                   throttle_duration_sec=5.0)
            return
        msg = CompressedImage()
        msg.header = header
        msg.format = 'jpeg'
        msg.data = buffer.tobytes()
        self.overlay_pub.publish(msg)

    def record(self, **seconds):
        ms = {key: value * 1000 for key, value in seconds.items()}

        if self.frames_to_skip > 0:
            self.skip_startup_frame(ms)
            return

        for key, value in ms.items():
            self.stats.setdefault(key, []).append(value)
        self.frames += 1
        now = self.get_clock().now()
        elapsed = (now - self.last_report).nanoseconds / 1e9
        if elapsed >= 5.0:
            parts = '  '.join(f'{key} {np.mean(values):.1f}/{np.max(values):.1f}'
                              for key, values in self.stats.items())
            self.get_logger().info(
                f'{self.frames / elapsed:.2f} Hz  [ms mean/max]  {parts}')
            self.stats.clear()
            self.frames = 0
            self.last_report = now

    def skip_startup_frame(self, ms):
        """Keep a startup frame out of the stats, but track its worst case."""
        for key, value in ms.items():
            self.startup_max[key] = max(self.startup_max.get(key, 0.0), value)
        self.frames_to_skip -= 1
        # Start the first report window at the last skipped frame, so the
        # Hz figure doesn't include startup.
        self.last_report = self.get_clock().now()

        if self.frames_to_skip == 0:
            parts = '  '.join(f'{key} {value:.1f}'
                              for key, value in self.startup_max.items())
            self.get_logger().info(
                f'startup (first {self.startup_frames} frames) [ms max]  {parts}')

    def destroy_node(self):
        self.engine.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
