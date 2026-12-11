r"""Calibrate the camera's intrinsics from checkerboard frames.

Detects the board's inner corners with sub-pixel accuracy in every frame,
runs OpenCV's calibration (pinhole model with plumb-bob distortion: k1, k2,
p1, p2, k3), drops views that fit much worse than the rest, and reports how
trustworthy the result is.

    python deploy/calibration/calibrate.py data/calibration/20261206 \
        --board 9x6 --square-mm 17.318 --out results/calibration/20261206

Several frame folders can be given (e.g. a second capture that fills image
regions the first one missed); they must come from the same camera settings.
Each folder's square size comes from its manifest.json (capture_frames.py
records it); --square-mm is used only for folders whose manifest has none.
Folders may use boards of different square size, e.g. a smaller board for
the image regions close to the camera, but all with the --board corner count:

    python deploy/calibration/calibrate.py data/calibration/20261209 \
        data/calibration/20261210_small --board 9x6 --square-mm 17.318 \
        --out results/calibration/20261210

Outputs in --out:
    camera_info.yaml     ROS camera_info format, for a camera_info publisher later
    calibration.json     everything behind it: per-view errors, uncertainties,
                         views used and dropped, coverage, view angles
    undistort_check.png  one frame, original and undistorted side by side

How to read the report:
    RMS reprojection error  how far, on average, the model puts each corner
                            from where it was detected. Well under 0.5 px is good.
    ± values                standard deviations of the estimates. Small
                            relative to the value (a few px or less for f,
                            cx, cy) means the views constrain them well.
    coverage                corners per image region. Empty regions, usually
                            the corners of the image, leave the distortion
                            there unconstrained.
    tilt                    angle between the board and the image plane.
                            Views tilted by 20-45° pin down the focal length;
                            boards held flat to the camera barely do.
    distortion shift        how far the lens moves image points, at most and
                            on average over the image. More telling than the
                            coefficients, which trade off against each other.

The square size only scales the board positions; the intrinsics (focal
length, principal point, distortion) do not depend on it.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

GRID = (4, 3)  # coverage grid: columns, rows


def parse_board(text):
    cols, rows = (int(v) for v in text.lower().split('x'))
    return cols, rows


def board_points(board, square_mm):
    """Corner positions on the board plane (z = 0), in millimetres."""
    cols, rows = board
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
    return np.hstack([grid * square_mm, np.zeros((cols * rows, 1), np.float32)])


def detect(gray, board):
    """Sub-pixel corners as N×1×2 float32 and the detector used, or (None, None).

    Either detector may find the board (the sector-based one copes better
    with some views, the classic one with others), but every detection is
    refined with cornerSubPix, so all views get the same corner estimate. On
    our 820×616 frames the sector-based detector's own sub-pixel positions
    were 0.2-0.4 px noisier and slightly biased in y; cornerSubPix moves
    them onto the same positions as the refined classic corners.
    """
    found, corners = cv2.findChessboardCornersSB(
        gray, board, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
    method = 'sb'
    if not found:
        found, corners = cv2.findChessboardCorners(
            gray, board,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        method = 'classic'
    if not found:
        return None, None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1),
                               criteria)
    return corners, method


def folder_square_mm(folder, board, fallback_mm):
    """Square size for one frame folder and where it came from.

    Taken from the folder's manifest.json (written by capture_frames.py),
    else from --square-mm. Also checks the manifest's board matches --board.
    """
    manifest_path = folder / 'manifest.json'
    manifest = (json.loads(manifest_path.read_text())
                if manifest_path.exists() else {})
    corners = manifest.get('board_inner_corners')
    if corners is not None and tuple(corners) != board:
        raise SystemExit(f'{folder} was captured with a {corners[0]}x{corners[1]} '
                         f'board, not {board[0]}x{board[1]}')
    if manifest.get('square_mm') is not None:
        return float(manifest['square_mm']), 'manifest'
    if fallback_mm is None:
        raise SystemExit(f'{folder} has no square_mm in manifest.json; '
                         'pass --square-mm')
    return fallback_mm, '--square-mm'


def calibrate(object_points, image_points, size, flags=0):
    """Run the calibration; return a dict of results."""
    # Start from an identity matrix: with CALIB_FIX_ASPECT_RATIO, OpenCV keeps
    # the start's fx/fy ratio (1); otherwise the start values are ignored.
    (rms, k, dist, rvecs, tvecs, std_intrinsic, _,
     per_view) = cv2.calibrateCameraExtended(
        object_points, image_points, size, np.eye(3), None, flags=flags)
    return {'rms': rms, 'K': k, 'dist': dist.ravel()[:5], 'rvecs': rvecs,
            'tvecs': tvecs, 'std': std_intrinsic.ravel(),
            'per_view': per_view.ravel()}


def view_geometry(rvecs, tvecs):
    """Tilt (degrees) and distance (mm) of the board in each view."""
    tilts, distances = [], []
    for rvec, tvec in zip(rvecs, tvecs):
        rotation, _ = cv2.Rodrigues(rvec)
        normal_z = abs(rotation[2, 2])          # board normal vs optical axis
        tilts.append(float(np.degrees(np.arccos(np.clip(normal_z, 0, 1)))))
        distances.append(float(np.linalg.norm(tvec)))
    return tilts, distances


def coverage(image_points, size):
    """Count the detected corners in each image region (rows × cols)."""
    width, height = size
    counts = np.zeros((GRID[1], GRID[0]), dtype=int)
    for corners in image_points:
        xy = corners.reshape(-1, 2)
        cols = np.clip((xy[:, 0] / width * GRID[0]).astype(int), 0, GRID[0] - 1)
        rows = np.clip((xy[:, 1] / height * GRID[1]).astype(int), 0, GRID[1] - 1)
        np.add.at(counts, (rows, cols), 1)
    return counts


def fov_degrees(k, size):
    width, height = size
    fx, fy = k[0, 0], k[1, 1]
    horizontal = 2 * np.degrees(np.arctan(width / (2 * fx)))
    vertical = 2 * np.degrees(np.arctan(height / (2 * fy)))
    # Diagonal from the corner directions of a pinhole with the same f
    # (distortion ignored; nominal lens figures are quoted the same way).
    diagonal = 2 * np.degrees(np.arctan(np.hypot(width / (2 * fx), height / (2 * fy))))
    return float(horizontal), float(vertical), float(diagonal)


def distortion_shift(k, dist, size, step=10):
    """Measure how far distortion moves points: max and mean px over the image."""
    width, height = size
    grid = np.mgrid[0:width:step, 0:height:step].T.reshape(-1, 1, 2).astype(np.float32)
    ideal = cv2.undistortPoints(grid, k, dist, P=k)
    shift = np.linalg.norm((ideal - grid).reshape(-1, 2), axis=1)
    worst = grid.reshape(-1, 2)[shift.argmax()]
    return float(shift.max()), float(shift.mean()), worst.tolist()


def scripts_git_state():
    """Commit of the calibration scripts, and whether they differ from it.

    "Modified" looks only at the tracked files in this script's folder, so
    new result files elsewhere in the repo don't count. Returns (None, None)
    outside a git checkout.
    """
    here = str(Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'],
                                capture_output=True, text=True, timeout=10)
        status = subprocess.run(['git', '-C', here, 'status', '--porcelain',
                                 '--untracked-files=no', '--', '.'],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    if commit.returncode != 0 or status.returncode != 0:
        return None, None
    return commit.stdout.strip(), bool(status.stdout.strip())


def sha256_16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def matrix_yaml(name, rows, cols, values):
    data = ', '.join(f'{v:.10g}' for v in np.asarray(values).ravel())
    return f'{name}:\n  rows: {rows}\n  cols: {cols}\n  data: [{data}]\n'


def write_camera_info(path, size, k, dist, p, camera_name):
    """camera_info YAML in the layout ROS's camera_calibration_parsers read."""
    text = (f'image_width: {size[0]}\n'
            f'image_height: {size[1]}\n'
            f'camera_name: {camera_name}\n'
            + matrix_yaml('camera_matrix', 3, 3, k)
            + 'distortion_model: plumb_bob\n'
            + matrix_yaml('distortion_coefficients', 1, 5, dist)
            + matrix_yaml('rectification_matrix', 3, 3, np.eye(3))
            + matrix_yaml('projection_matrix', 3, 4, p))
    Path(path).write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('frames', nargs='+',
                        help='one or more folders with captured PNG frames')
    parser.add_argument('--board', default='9x6', help='inner corners, across x down')
    parser.add_argument('--square-mm', type=float,
                        help='square size for folders whose manifest.json does '
                             'not record one (captures before it was recorded)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--camera-name', default='imx219')
    parser.add_argument('--drop-factor', type=float, default=3.0,
                        help='drop views whose error exceeds this × the median')
    parser.add_argument('--fix-k3', action='store_true',
                        help='hold k3 at 0 (simpler model: k1, k2, p1, p2)')
    parser.add_argument('--fix-aspect', action='store_true',
                        help='force fx = fy (square pixels, same scaling on both axes)')
    args = parser.parse_args()

    folders = [Path(f).expanduser().resolve() for f in args.frames]
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    board = parse_board(args.board)
    git_commit, git_modified = scripts_git_state()
    if git_modified:
        print(f'warning: deploy/calibration differs from commit {git_commit}; '
              'commit first, so the result names the code that produced it')
    squares = {f: folder_square_mm(f, board, args.square_mm) for f in folders}
    for f, (mm, source) in squares.items():
        print(f'{f}: square {mm:g} mm (from {source})')

    # --- detect ----------------------------------------------------------
    files = [path for folder in folders for path in sorted(folder.glob('*.png'))]
    if not files:
        raise SystemExit(f'no PNG frames in {", ".join(map(str, folders))}')

    # Every folder must come from the same camera settings.
    params = {f: (f / 'camera_params.yaml').read_text()
              for f in folders if (f / 'camera_params.yaml').exists()}
    if len(set(params.values())) > 1:
        raise SystemExit('the folders have different camera_params.yaml; '
                         'a calibration belongs to one set of camera settings')
    if len(params) < len(folders):
        print('warning: no camera_params.yaml in some folders; '
              'make sure the camera settings were the same')
    size, views = None, []
    for path in files:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            raise SystemExit(f'{path.name} is {gray.shape[1]}×{gray.shape[0]}, '
                             f'the others {size[0]}×{size[1]}')
        corners, method = detect(gray, board)
        name = path.name if len(folders) == 1 else f'{path.parent.name}/{path.name}'
        views.append({'file': name, 'path': path, 'method': method,
                      'corners': corners,
                      'square_mm': squares[path.parent.resolve()][0]})
    found = [v for v in views if v['corners'] is not None]
    print(f'{len(files)} frames, board found in {len(found)} '
          f'({sum(v["method"] == "sb" for v in found)} sector-based, '
          f'{sum(v["method"] == "classic" for v in found)} classic)')
    for v in views:
        if v['corners'] is None:
            print(f'  not found: {v["file"]}')
    if len(found) < 10:
        raise SystemExit('fewer than 10 usable views; capture more')

    # --- calibrate, drop outliers, calibrate again -----------------------
    def run(selected):
        return calibrate([board_points(board, v['square_mm']) for v in selected],
                         [v['corners'] for v in selected], size,
                         (cv2.CALIB_FIX_K3 if args.fix_k3 else 0)
                         | (cv2.CALIB_FIX_ASPECT_RATIO if args.fix_aspect else 0))

    first = run(found)
    limit = args.drop_factor * float(np.median(first['per_view']))
    used = [v for v, e in zip(found, first['per_view']) if e <= limit]
    dropped = [(v, float(e)) for v, e in zip(found, first['per_view']) if e > limit]
    result = run(used) if dropped else first

    # --- report ----------------------------------------------------------
    k, dist, std = result['K'], result['dist'], result['std'].copy()
    # OpenCV reports a standard deviation of 0 for every parameter it does not
    # estimate itself. With --fix-aspect it estimates fy and sets fx = fy, so
    # fx shares fy's uncertainty. With --fix-k3, k3 is held at 0 and has no
    # uncertainty; it is reported as held (None in the JSON).
    if args.fix_aspect:
        std[0] = std[1]
    if args.fix_k3:
        std[8] = np.nan
    tilts, distances = view_geometry(result['rvecs'], result['tvecs'])
    counts = coverage([v['corners'] for v in used], size)
    fov = fov_degrees(k, size)
    shift_max, shift_mean, shift_where = distortion_shift(k, dist, size)

    print(f'\nRMS reprojection error  {first["rms"]:.3f} px with all {len(found)} views')
    if dropped:
        print(f'dropped (error > {limit:.3f} px): '
              + ', '.join(f'{v["file"]} ({e:.2f})' for v, e in dropped))
        print(f'RMS reprojection error  {result["rms"]:.3f} px with {len(used)} views')
    print(f'\nfx {k[0, 0]:8.2f} ± {std[0]:.2f} px    fy {k[1, 1]:8.2f} ± {std[1]:.2f} px')
    print(f'cx {k[0, 2]:8.2f} ± {std[2]:.2f} px    cy {k[1, 2]:8.2f} ± {std[3]:.2f} px'
          f'    (image centre {size[0] / 2:.1f}, {size[1] / 2:.1f})')
    names = ['k1', 'k2', 'p1', 'p2', 'k3']
    print('distortion  ' + '  '.join(
        f'{n} {d:+.4f} (held)' if np.isnan(s) else f'{n} {d:+.4f} ± {s:.4f}'
        for n, d, s in zip(names, dist, std[4:9])))
    print(f'distortion shift  max {shift_max:.1f} px (at x {shift_where[0]:.0f}, '
          f'y {shift_where[1]:.0f}), mean {shift_mean:.1f} px'
          + ('    [k3 held at 0]' if args.fix_k3 else '')
          + ('    [fx = fy]' if args.fix_aspect else ''))
    print(f'field of view  {fov[0]:.1f}° horizontal, {fov[1]:.1f}° vertical, '
          f'{fov[2]:.1f}° diagonal (pinhole, distortion ignored)')
    print(f'views  tilt {min(tilts):.0f}–{max(tilts):.0f}° (median {np.median(tilts):.0f}°), '
          f'distance {min(distances):.0f}–{max(distances):.0f} mm')
    print('corners per image region:')
    for row in counts:
        print('    ' + ' '.join(f'{n:5d}' for n in row))
    if (counts == 0).any():
        print('  warning: some regions have no corners; distortion there is a guess')
    worst = sorted(zip(result['per_view'], [v['file'] for v in used]), reverse=True)[:3]
    print('worst views  ' + ', '.join(f'{name} {e:.3f} px' for e, name in worst))

    # --- write -----------------------------------------------------------
    # Projection matrix for the rectified image, as ROS's calibrator does it:
    # alpha=0 keeps only valid pixels (no black borders).
    p_k, _ = cv2.getOptimalNewCameraMatrix(k, dist, size, alpha=0)
    p = np.hstack([p_k, np.zeros((3, 1))])
    write_camera_info(out / 'camera_info.yaml', size, k, dist, p, args.camera_name)

    sample = cv2.imread(str(used[0]['path']))
    undistorted = cv2.undistort(sample, k, dist, None, p_k)
    cv2.imwrite(str(out / 'undistort_check.png'), np.hstack([sample, undistorted]))

    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'opencv': cv2.__version__,
        'scripts_git_commit': git_commit,
        'scripts_modified': git_modified,
        'frame_folders': [str(f) for f in folders],
        'board_inner_corners': list(board),
        'square_mm_by_folder': {str(f): {'square_mm': mm, 'from': source}
                                for f, (mm, source) in squares.items()},
        'image_size': list(size),
        'model': 'pinhole, plumb_bob (k1, k2, p1, p2, k3)'
                 + (', k3 held at 0' if args.fix_k3 else '')
                 + (', fx = fy' if args.fix_aspect else ''),
        'rms_px_all_views': first['rms'],
        'rms_px': result['rms'],
        'drop_limit_px': limit,
        'K': k.tolist(),
        'dist': dist.tolist(),
        'std': {name: None if np.isnan(s) else float(s)
                for name, s in zip(['fx', 'fy', 'cx', 'cy'] + names, std[:9])},
        'distortion_shift_px': {'max': shift_max, 'mean': shift_mean,
                                'max_at': shift_where},
        'fov_deg': {'horizontal': fov[0], 'vertical': fov[1], 'diagonal': fov[2]},
        'projection_alpha0': p.tolist(),
        'coverage_corners': counts.tolist(),
        'views': [{'file': v['file'], 'sha256_16': sha256_16(v['path']),
                   'method': v['method'], 'square_mm': v['square_mm'],
                   'error_px': float(e),
                   'tilt_deg': t, 'distance_mm': d}
                  for v, e, t, d in zip(used, result['per_view'], tilts, distances)],
        'dropped': [{'file': v['file'], 'sha256_16': sha256_16(v['path']),
                     'error_px': e} for v, e in dropped],
        'not_found': [v['file'] for v in views if v['corners'] is None],
        'camera_params': next(iter(params.values()), None),
    }
    (out / 'calibration.json').write_text(json.dumps(report, indent=2))
    print(f'\nwrote {out}/camera_info.yaml, calibration.json, undistort_check.png')


if __name__ == '__main__':
    main()
