r"""Check how well a finished calibration fits a set of frames it was not fitted to.

For each frame, detects the board (with calibrate.py's own detection), finds
the board's pose with the given intrinsics held fixed, and measures how far
the reprojected corners land from the detected ones. Fitting a calibration to
its own frames always looks good; frames from another session show whether
it describes the camera or only that one set of views.

    python deploy/calibration/check_calibration.py \
        results/calibration/20261206/camera_info.yaml \
        data/calibration/20261209_17.318mm

Views whose error exceeds --drop-factor × the folder's median are reported
by name and left out of the main RMS, by the same rule calibrate.py uses to
drop views, so the result compares directly with the RMS calibrate.py
reports. The RMS over all views is printed too.

Compare the result with the RMS of the calibration fitted to those frames
themselves. The RMS is dominated by corner-detection noise, so read small
differences carefully. In a synthetic test (RMS 0.146 px for the true model):
    focal length 1% off   0.152 px
    principal point 5 px  0.148-0.149 px
    k1 off by 0.02        0.267 px
Focal length and principal point errors of that size are mostly absorbed by
the board's estimated pose, so this check mainly tests the distortion. That
is also why they matter little when measuring on a plane (the table) whose
pose is estimated with the same calibration.

Each folder's board is checked against --board, and its square size read
from its manifest.json as calibrate.py does. The square size does not affect
the result, though: a wrong scale only moves the estimated board distance.
"""

import argparse
from pathlib import Path

from calibrate import board_points, detect, folder_square_mm, parse_board
import cv2
import numpy as np
import yaml


def load_camera_info(path):
    info = yaml.safe_load(Path(path).read_text())
    k = np.array(info['camera_matrix']['data'], dtype=np.float64).reshape(3, 3)
    dist = np.array(info['distortion_coefficients']['data'], dtype=np.float64)
    return k, dist, (info['image_width'], info['image_height'])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('camera_info', help='camera_info.yaml written by calibrate.py')
    parser.add_argument('frames', nargs='+', help='one or more frame folders')
    parser.add_argument('--board', default='9x6', help='inner corners, across x down')
    parser.add_argument('--square-mm', type=float, default=17.318,
                        help='for folders whose manifest.json has no square size')
    parser.add_argument('--drop-factor', type=float, default=3.0,
                        help="leave out views whose error exceeds this × the median "
                             "(calibrate.py's rule)")
    args = parser.parse_args()

    k, dist, size = load_camera_info(args.camera_info)
    board = parse_board(args.board)
    print(f'{args.camera_info}: fx {k[0, 0]:.2f} fy {k[1, 1]:.2f} '
          f'cx {k[0, 2]:.2f} cy {k[1, 2]:.2f}')

    for folder in args.frames:
        folder = Path(folder).expanduser().resolve()
        square_mm, _ = folder_square_mm(folder, board, args.square_mm)
        template = board_points(board, square_mm)
        names, errors, skipped = [], [], 0
        for path in sorted(folder.glob('*.png')):
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if (gray.shape[1], gray.shape[0]) != tuple(size):
                raise SystemExit(f'{path.name} is {gray.shape[1]}×{gray.shape[0]}, '
                                 f'the calibration {size[0]}×{size[1]}')
            corners, _ = detect(gray, board)
            if corners is None:
                skipped += 1
                continue
            ok, rvec, tvec = cv2.solvePnP(template, corners, k, dist)
            if not ok:
                skipped += 1
                continue
            projected, _ = cv2.projectPoints(template, rvec, tvec, k, dist)
            residual = projected.reshape(-1, 2) - corners.reshape(-1, 2)
            names.append(path.name)
            errors.append(float(np.sqrt((residual ** 2).sum(axis=1).mean())))
        errors = np.array(errors)
        if errors.size == 0:
            print(f'  {folder}: no usable frames')
            continue
        # Same definition as calibrate.py's RMS: root of the mean squared
        # error over all corners of all views (every view has the same
        # number of corners).
        limit = args.drop_factor * float(np.median(errors))
        kept = errors <= limit
        rms = float(np.sqrt((errors[kept] ** 2).mean()))
        rms_all = float(np.sqrt((errors ** 2).mean()))
        print(f'  {folder.name}: RMS {rms:.3f} px over {kept.sum()} frames '
              f'(median view {np.median(errors):.3f}); all {errors.size} frames '
              f'{rms_all:.3f}' + (f'; {skipped} not detected' if skipped else ''))
        outliers = [f'{n} ({e:.2f})' for n, e, k in zip(names, errors, kept) if not k]
        if outliers:
            print(f'    left out (error > {limit:.3f} px): ' + ', '.join(outliers))
        worst = sorted(((e, n) for n, e, k in zip(names, errors, kept) if k),
                       reverse=True)[:3]
        print('    worst kept  ' + ', '.join(f'{n} {e:.3f}' for e, n in worst))


if __name__ == '__main__':
    main()
