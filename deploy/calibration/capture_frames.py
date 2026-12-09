"""Save camera frames for calibration while a checkerboard is moved around.

Subscribes to the camera topic and checks the newest frame a few times per
second. A frame is saved as a lossless PNG when three things hold: the whole
board is detected, the board has not moved since the previous check (no
motion blur), and the view differs enough from every frame saved so far (no
duplicates). Taking frames from the topic, rather than opening the camera
separately, guarantees they are exactly the images the pipeline sees.

Run on the Jetson with the camera running (e.g. the full launch with
viewer:=true, so you can aim using the overlay in Foxglove), the workspace
sourced and ~/venvs/tabletop active:

    python deploy/calibration/capture_frames.py --out data/calibration/20261206 \
        --board 9x6 --square-mm 17.318

The board size goes into the folder's manifest.json, where calibrate.py
reads it, so each folder records which board it was captured with.

Hold each pose for about a second. The log shows a coverage grid: how many
saved frames have board corners in each region of the image. Stops after
--max-frames, or with Ctrl-C; the manifest is rewritten after every save.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import cv2
from cv_bridge import CvBridge
import numpy as np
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

# Coverage grid over the image: columns, rows.
GRID = (4, 3)


def parse_board(text):
    """Turn '9x6' into (9, 6): inner corners across and down."""
    cols, rows = (int(v) for v in text.lower().split('x'))
    return cols, rows


def find_corners(gray, board):
    """Quick check for the full board. Returns an N×2 array or None.

    Good enough to decide whether to save a frame; the calibration script
    detects the corners again, with sub-pixel accuracy.
    """
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    found, corners = cv2.findChessboardCorners(gray, board, flags=flags)
    return corners.reshape(-1, 2) if found else None


def displacement(a, b):
    """Largest corner movement between two detections, in pixels.

    The detector can return the same board's corners in reverse order, so
    both orders are compared and the smaller result is used.
    """
    forward = np.linalg.norm(a - b, axis=1).max()
    backward = np.linalg.norm(a - b[::-1], axis=1).max()
    return float(min(forward, backward))


def grid_cells(corners, width, height):
    """Coverage cells (row, col) that contain at least one corner."""
    cols = np.clip((corners[:, 0] / width * GRID[0]).astype(int), 0, GRID[0] - 1)
    rows = np.clip((corners[:, 1] / height * GRID[1]).astype(int), 0, GRID[1] - 1)
    return sorted(set(zip(rows.tolist(), cols.tolist())))


def run(cmd):
    """Run a command; return its stdout, or None with a reason."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if result.returncode != 0:
        return None, result.stderr.strip()
    return result.stdout, None


class CaptureNode(Node):
    def __init__(self, args):
        super().__init__('calibration_capture')
        self.args = args
        self.board = parse_board(args.board)
        self.out = Path(args.out).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        if any(self.out.glob('frame_*.png')):
            raise RuntimeError(f'{self.out} already has frames; use a new folder')

        self.bridge = CvBridge()
        self.latest = None        # newest message, taken by the next check
        self.previous = None      # corners found at the previous check
        self.saved = []           # corners of every saved frame
        self.coverage = np.zeros((GRID[1], GRID[0]), dtype=int)
        self.done = False

        script_dir = str(Path(__file__).resolve().parent)
        commit, _ = run(['git', '-C', script_dir, 'rev-parse', '--short', 'HEAD'])
        status, _ = run(['git', '-C', script_dir, 'status', '--porcelain'])
        self.manifest = {
            'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'topic': args.topic,
            'board_inner_corners': list(self.board),
            'square_mm': args.square_mm,
            'git_commit': commit.strip() if commit else None,
            'git_dirty': bool(status.strip()) if status is not None else None,
            'image_size': None,
            'frames': [],
        }

        # The calibration belongs to these settings (mode, size, flip), so
        # store them next to the frames.
        params, error = run(['ros2', 'param', 'dump', args.camera_node])
        if params is None:
            self.get_logger().warn(
                f'could not dump {args.camera_node} parameters ({error}); '
                'record the camera settings yourself')
        else:
            (self.out / 'camera_params.yaml').write_text(params)

        self.create_subscription(Image, args.topic, self.on_image, LATEST_FRAME_QOS)
        self.create_timer(1.0 / args.rate, self.check)
        self.get_logger().info(
            f'looking for a {self.board[0]}×{self.board[1]} board on {args.topic}; '
            f'saving up to {args.max_frames} frames to {self.out}')

    def on_image(self, msg):
        self.latest = msg

    def check(self):
        msg, self.latest = self.latest, None
        if msg is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        corners = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.board)
        previous, self.previous = self.previous, corners
        if corners is None or previous is None:
            return
        if displacement(corners, previous) > self.args.still_px:
            return                                   # still moving
        if any(displacement(corners, s) < self.args.min_move_px for s in self.saved):
            return                                   # too close to a saved view
        self.save(frame, msg, corners)

    def save(self, frame, msg, corners):
        height, width = frame.shape[:2]
        name = f'frame_{len(self.saved):03d}.png'
        cv2.imwrite(str(self.out / name), frame)    # PNG: lossless
        self.saved.append(corners)
        cells = grid_cells(corners, width, height)
        for row, col in cells:
            self.coverage[row, col] += 1

        self.manifest['image_size'] = [width, height]
        self.manifest['frames'].append({
            'file': name,
            'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'cells': [list(c) for c in cells],
        })
        (self.out / 'manifest.json').write_text(json.dumps(self.manifest, indent=2))

        grid = '\n'.join('    ' + ' '.join(f'{n:3d}' for n in row)
                         for row in self.coverage)
        self.get_logger().info(
            f'saved {name} ({len(self.saved)}/{self.args.max_frames}); '
            f'frames per image region:\n{grid}')
        if len(self.saved) >= self.args.max_frames:
            self.done = True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', required=True, help='new folder for the frames')
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--camera-node', default='/camera/camera_node')
    parser.add_argument('--board', default='9x6', help='inner corners, across x down')
    parser.add_argument('--square-mm', type=float, required=True,
                        help='square size of the board shown, as make_checkerboard.py '
                             'prints it; recorded in manifest.json')
    parser.add_argument('--rate', type=float, default=4.0, help='checks per second')
    parser.add_argument('--still-px', type=float, default=2.0,
                        help='max corner movement between checks to count as still')
    parser.add_argument('--min-move-px', type=float, default=25.0,
                        help='min corner movement from every saved view')
    parser.add_argument('--max-frames', type=int, default=40)
    args = parser.parse_args()

    rclpy.init()
    node = CaptureNode(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'{len(node.saved)} frames in {node.out}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
