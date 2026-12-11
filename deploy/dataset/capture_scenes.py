r"""Save one frame per table arrangement while building the dataset.

Subscribes to the camera topic and checks the newest frame a few times per
second. After something has moved (hands arranging objects, a lamp switched
on) and the scene has then been still for --still-seconds, the frame is saved
as a lossless PNG, provided it differs from the last saved frame. The routine
is: arrange, step back, wait about a second, rearrange.

Taking frames from the topic guarantees they are exactly the images the
pipeline sees, so training can use the Jetson's own preprocessing.

Each run is one session, saved to data/captures/<block>/<date_time>_<lighting>/
with a manifest.json: block, lighting, note, camera parameters, git commit,
thresholds, and per frame its file, SHA-256 prefix, time, how much of the
scene changed and the mean brightness. Sessions are the unit for splitting
into training, validation and test, so start a new session whenever the
lighting or the block changes.

    python deploy/dataset/capture_scenes.py --block train --lighting lamp
    python deploy/dataset/capture_scenes.py --block heldout --lighting daylight

Run on the Jetson with the camera running, the workspace sourced and
~/venvs/tabletop active. Stop with Ctrl-C. Deleting a bad frame afterwards
(a hand left in view) is fine: later tools work from the files present and
look up their metadata in the manifest by file name. With --verbose the
motion level is logged every 2 s, to tune the thresholds on the first run.

How a frame is judged: the frame is reduced to grey, a quarter of its size,
and blurred lightly, so sensor noise and the colour cast don't count. Two
such images are compared pixel by pixel; a pixel counts as changed if it
differs by more than --level grey levels. "Motion" is the fraction of changed
pixels between two checks; "change" the fraction between the current frame
and the last saved one.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

# Best effort like the camera, newest frame only.
LATEST_FRAME_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


def small_gray(frame):
    """Grey image at a quarter of the size, lightly blurred, for comparisons."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    small = cv2.resize(gray, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def changed_fraction(a, b, level):
    """Fraction of pixels that differ by more than `level` grey levels."""
    return float((cv2.absdiff(a, b) > level).mean())


class SceneTrigger:
    """Decide when to save: after a disturbance, once the scene is still again.

    Requiring a disturbance first (motion above --disturb-fraction) means a
    scene that only drifts slowly, e.g. with daylight, is not saved twice.
    """

    def __init__(self, level, still_fraction, still_seconds, disturb_fraction,
                 min_change):
        self.level = level
        self.still_fraction = still_fraction
        self.still_seconds = still_seconds
        self.disturb_fraction = disturb_fraction
        self.min_change = min_change
        self.previous = None      # small image at the previous check
        self.saved = None         # small image of the last saved frame
        self.still_since = None   # time the scene last became still
        self.armed = True         # disturbed since the last save; the first scene counts
        self.motion = 0.0         # last motion value, for logging

    def update(self, small, now):
        """Feed one check; return True when this frame should be saved."""
        self.motion = (0.0 if self.previous is None
                       else changed_fraction(small, self.previous, self.level))
        self.previous = small
        if self.motion > self.disturb_fraction:
            self.armed = True
        if self.motion > self.still_fraction:
            self.still_since = None
            return False
        if self.still_since is None:
            self.still_since = now
        if not self.armed or now - self.still_since < self.still_seconds:
            return False
        if (self.saved is not None
                and changed_fraction(small, self.saved, self.level) < self.min_change):
            self.armed = False    # settled back into the saved arrangement
            return False
        return True

    def change_from_saved(self, small):
        return 1.0 if self.saved is None else changed_fraction(small, self.saved, self.level)

    def mark_saved(self, small):
        self.saved = small
        self.armed = False


def run(cmd):
    """Run a command; return its stdout, or None if it failed."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def scripts_git_state():
    """Commit of this script's folder, and whether its tracked files differ."""
    here = str(Path(__file__).resolve().parent)
    commit = run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'])
    status = run(['git', '-C', here, 'status', '--porcelain',
                  '--untracked-files=no', '--', '.'])
    if commit is None or status is None:
        return None, None
    return commit.strip(), bool(status.strip())


class CaptureNode(Node):
    def __init__(self, args):
        super().__init__('scene_capture')
        self.args = args
        folder = f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_{args.lighting}'
        self.out = Path(args.out_root).expanduser() / args.block / folder
        self.out.mkdir(parents=True, exist_ok=False)

        self.bridge = CvBridge()
        self.latest = None        # newest message, taken by the next check
        self.trigger = SceneTrigger(args.level, args.still_fraction, args.still_seconds,
                                    args.disturb_fraction, args.min_change)
        self.last_report = time.monotonic()

        commit, modified = scripts_git_state()
        if modified:
            self.get_logger().warn(
                f'deploy/dataset differs from commit {commit}; commit first, '
                'so the manifest names the code that produced the frames')
        self.manifest = {
            'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'block': args.block,
            'lighting': args.lighting,
            'note': args.note,
            'topic': args.topic,
            'scripts_git_commit': commit,
            'scripts_modified': modified,
            'thresholds': {'level': args.level, 'still_fraction': args.still_fraction,
                           'still_seconds': args.still_seconds,
                           'disturb_fraction': args.disturb_fraction,
                           'min_change': args.min_change},
            'image_size': None,
            'frames': [],
        }
        self.write_manifest()

        # The frames belong to these camera settings, so store them alongside.
        params = run(['ros2', 'param', 'dump', args.camera_node])
        if params is None:
            self.get_logger().warn(f'could not dump {args.camera_node} parameters; '
                                   'record the camera settings yourself')
        else:
            (self.out / 'camera_params.yaml').write_text(params)

        self.create_subscription(Image, args.topic, self.on_image, LATEST_FRAME_QOS)
        self.create_timer(1.0 / args.rate, self.check)
        self.get_logger().info(
            f'session {self.out}: arrange the objects, step back, '
            f'wait {args.still_seconds:g} s; Ctrl-C to stop')

    def on_image(self, msg):
        self.latest = msg

    def check(self):
        msg, self.latest = self.latest, None
        if msg is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        small = small_gray(frame)
        now = time.monotonic()
        if self.trigger.update(small, now):
            self.save(frame, msg, small)
        if self.args.verbose and now - self.last_report >= 2.0:
            self.get_logger().info(
                f'motion {self.trigger.motion:.4f}, change from last saved '
                f'{self.trigger.change_from_saved(small):.4f}, '
                f'{"armed" if self.trigger.armed else "waiting for a disturbance"}')
            self.last_report = now

    def save(self, frame, msg, small):
        change = self.trigger.change_from_saved(small)
        ok, png = cv2.imencode('.png', frame)       # lossless
        if not ok:
            self.get_logger().warn('PNG encoding failed; frame not saved')
            return
        data = png.tobytes()
        name = f'scene_{len(self.manifest["frames"]):04d}.png'
        (self.out / name).write_bytes(data)
        self.trigger.mark_saved(small)

        height, width = frame.shape[:2]
        self.manifest['image_size'] = [width, height]
        self.manifest['frames'].append({
            'file': name,
            'sha256_16': hashlib.sha256(data).hexdigest()[:16],
            'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'saved_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'changed_fraction': round(change, 4),
            'mean_brightness': round(float(frame.mean()), 1),
        })
        self.write_manifest()
        self.get_logger().info(
            f'saved {name} ({len(self.manifest["frames"])} in this session), '
            f'{change:.1%} of the scene changed')

    def write_manifest(self):
        (self.out / 'manifest.json').write_text(json.dumps(self.manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--block', required=True, choices=['train', 'heldout'],
                        help='train: training objects only; heldout: scenes with '
                             'held-out objects (unseen-object test)')
    parser.add_argument('--lighting', required=True,
                        help='short label for the session folder, e.g. lamp, room, daylight')
    parser.add_argument('--note', default='', help='free text stored in the manifest')
    parser.add_argument('--out-root', default='data/captures')
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--camera-node', default='/camera/camera_node')
    parser.add_argument('--rate', type=float, default=5.0, help='checks per second')
    parser.add_argument('--level', type=int, default=12,
                        help='grey levels a pixel must change by to count as changed')
    parser.add_argument('--still-fraction', type=float, default=0.002,
                        help='motion at or below this counts as still')
    parser.add_argument('--still-seconds', type=float, default=1.0,
                        help='how long the scene must be still before saving')
    parser.add_argument('--disturb-fraction', type=float, default=0.01,
                        help='motion above this counts as a disturbance (arms the next save)')
    parser.add_argument('--min-change', type=float, default=0.003,
                        help='minimum change from the last saved frame to save again')
    parser.add_argument('--verbose', action='store_true',
                        help='log the motion level every 2 s')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.lighting):
        parser.error('--lighting may only contain letters, digits, - and _')

    rclpy.init()
    node = CaptureNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'{len(node.manifest["frames"])} frames in {node.out}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
