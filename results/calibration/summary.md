# Camera calibration: summary

IMX219-77 on CAM0, sensor mode 3 (1640×1232, 2×2 binned, full field of view), scaled to 820×616 by `nvvidconv`, `flip_method: 2`, 30 fps. The intrinsics below belong to exactly these settings; each capture folder records them in `camera_params.yaml`. Scripts in `deploy/calibration/` (commit `af23c0f`), OpenCV 4.6.0 on the Jetson.

## Calibration in use

**`20261211_final/`**: both capture sessions combined, 78 of 80 views, model fx = fy with plumb-bob distortion (k1, k2, k3, p1, p2).

| | Value |
|---|---|
| Focal length f (fx = fy) | 638.85 ± 0.50 px (≈ 2.86 mm at 4.48 µm per output pixel) |
| Principal point (cx, cy) | 415.67 ± 0.31, 299.95 ± 0.49 px (image centre 410, 308) |
| k1, k2, k3 | +0.2006 ± 0.0016, −0.5198 ± 0.0085, +0.3990 ± 0.0124 |
| p1, p2 | −0.0019 ± 0.0002, −0.0004 ± 0.0002 |
| RMS reprojection error | 0.151 px (0.179 px with the dropped view) |
| Distortion shift | max 11.6 px (image corner at 0, 0), mean 5.6 px |
| Field of view | 65.4° horizontal, 51.5° vertical, 77.5° diagonal |

The ± values are OpenCV's estimates and are optimistic (they assume a perfect model). The repeatability between the two sessions is the more honest uncertainty: about 1.4 px (0.2%) in f and about 0.6 px in the principal point.

## Method

- **Target:** checkerboard on an iPad 10 screen (2360×1640 px, 264 ppi), 10×7 squares of 180 px, i.e. 9×6 inner corners, 17.318 mm per square from the pixel density (ruler check: 9 squares = 155.9 mm). The square size only scales the board positions; the intrinsics do not depend on it.
- **Capture** (`capture_frames.py`): frames taken from `/camera/image_raw`, saved as PNG when the whole board is found, held still and different from every saved view. Boards flat on the table and tilted 26–53° in different directions, 155–442 mm from the camera.
- **Detection** (`calibrate.py`): sector-based detector, classic detector as fallback; every detection refined with `cornerSubPix`. The sector-based detector's own sub-pixel positions were 0.2–0.4 px noisier and slightly biased in y on these frames (commit `aad5536`).
- **Fit:** `cv2.calibrateCameraExtended`; views with an error above 3× the median are dropped and the calibration is repeated.
- **Frames** are not in git (`data/calibration/<session>/`); each `calibration.json` lists their SHA-256 prefixes.

## Capture sessions

As first calibrated, full model (fx and fy free, k3 free):

| | `20261206/` | `20261209_17.318mm/` |
|---|---|---|
| Views used | 39 of 40 (frame_025 dropped, 0.82 px) | 38 of 40 (frame_028: board not found; frame_012 dropped, 0.87 px, lamp glare) |
| Detection | old: sector-based corners not refined (29 of 39 views) | current: every detection refined (29 classic, 9 sector-based) |
| Corners in the bottom third of the image (4 regions) | 0, 0, 2, 2 | 7, 7, 17, 6 |
| RMS | 0.280 px | 0.160 px |
| fx, fy | 643.34 ± 1.95, 644.40 ± 1.70 px | 639.24 ± 0.74, 637.28 ± 0.70 px |
| cx, cy | 415.76 ± 0.91, 299.33 ± 2.62 px | 415.44 ± 0.43, 297.60 ± 1.06 px |
| Diagonal field of view | 77.1° | 77.5° |

The focal lengths differ by 0.6% (fx) and 1.1% (fy), several times the reported ±. The sections below trace this to the detection.

## Model choice (`20261211_comparisons/`, frames of 2026-12-09)

| Model (run) | Free intrinsics | RMS | f | cx, cy | k1, k2, k3 | Distortion shift max / mean |
|---|---|---|---|---|---|---|
| Full (`full/`) | 9 | 0.160 px | 639.24 / 637.28 | 415.44, 297.60 | +0.2041, −0.5438, +0.4360 | 12.5 / 5.6 px |
| fx = fy (`fix_aspect/`) | 8 | 0.161 px | 638.09 | 415.44, 300.44 | +0.2032, −0.5348, +0.4231 | 12.4 / 5.6 px |
| fx = fy, k3 = 0 (`fix_aspect_k3/`) | 7 | 0.189 px | 639.74 | 417.69, 300.43 | +0.1494, −0.2433, 0 | 10.3 / 4.9 px |

Rule: keep the simplest model whose RMS stays within about 0.01 px of the full model's.

- **fx = fy: kept** (+0.001 px). It is also physically expected: the sensor has square pixels, mode 3 bins 2×2 and `nvvidconv` halves both axes. With the constraint, cy moved by 2.8 px and its ± fell from 1.06 to 0.67 px; with few corners in the bottom third, fy and cy could partly compensate each other.
- **k3 = 0: rejected** (+0.028 px). The radial correction grows to about 2.3% halfway to the image corners and falls back towards them; two terms cannot follow that turn. A held-out comparison agreed: 0.164 px with k3, 0.203 px without (commit `0588aa2`).

## Why the sessions disagreed: the corner detection

The 2026-12-06 frames were calibrated again with the current detection and the chosen model (`20261211_comparisons/1206_redetect/`):

| | 2026-12-06, re-detected | 2026-12-09 | Difference |
|---|---|---|---|
| Views used | 40 of 40 (30 sector-based, 10 classic) | 38 of 40 | — |
| RMS | 0.139 px (was 0.280 px with the old detection) | 0.161 px | — |
| f (fx = fy) | 639.53 ± 0.83 px | 638.09 ± 0.67 px | 1.4 px (0.2%) |
| cx, cy | 416.06 ± 0.43, 299.81 ± 0.76 px | 415.44 ± 0.43, 300.44 ± 0.67 px | 0.6, 0.6 px |
| k1, k2, k3 | +0.1881, −0.4309, +0.2223 | +0.2032, −0.5348, +0.4231 | — |

- With the same detection, every difference is within about 1.4× the combined ±; the gap in f shrank from 4–7 px to 1.4 px. **The corner detection, not the camera, caused most of the difference.** Changing only how corners are located moved the focal length by about 4 px, more than the ± values allowed for: the detector is part of the measuring instrument.
- The coefficients differ (k3 0.22 vs 0.42), but the distortion curves agree within 0.2% up to about three-quarters of the way to the image corners (computed from the coefficients above). They drift apart only beyond that, where the 2026-12-06 frames have few or no corners; the largest difference, 11.5 px, is at the bottom-left image corner. The three radial coefficients trade off against each other, so the curve is what to compare.
- The lower RMS of the 2026-12-06 frames does not make them better: they avoid the hardest image regions (edges, bottom corners).

## Cross-checks between the sessions

`check_calibration.py` holds a finished calibration fixed, fits only each board's pose, and applies the same outlier rule as `calibrate.py`:

```
$ python deploy/calibration/check_calibration.py results/calibration/20261206/camera_info.yaml data/calibration/20261209_17.318mm
results/calibration/20261206/camera_info.yaml: fx 643.34 fy 644.40 cx 415.76 cy 299.33
  20261209_17.318mm: RMS 0.174 px over 38 frames (median view 0.174); all 39 frames 0.221; 1 not detected
    left out (error > 0.521 px): frame_012.png (0.87)
    worst kept  frame_006.png 0.332, frame_025.png 0.249, frame_027.png 0.213

$ python deploy/calibration/check_calibration.py results/calibration/20261209_17.318mm/camera_info.yaml data/calibration/20261206
results/calibration/20261209_17.318mm/camera_info.yaml: fx 639.24 fy 637.28 cx 415.44 cy 297.60
  20261206: RMS 0.141 px over 40 frames (median view 0.139); all 40 frames 0.141
    worst kept  frame_010.png 0.185, frame_019.png 0.181, frame_020.png 0.171
```

- The 2026-12-06 calibration fits the 2026-12-09 frames at 0.174 px, against 0.160 px for their own calibration. Board views barely reveal focal-length or principal-point errors, because each board's estimated pose absorbs them (in a synthetic test, f off by 1% added 0.006 px, the principal point off by 5 px about 0.003 px, while k1 off by 0.02 added 0.12 px). So this check mainly tests the distortion, and +0.014 px means the distortion is consistent: the lens was not disturbed between the sessions.
- The 2026-12-09 calibration fits the 2026-12-06 frames at 0.141 px, practically their own fit with the same detection (0.139 px). The old 0.280 px is not comparable: the check detects corners with the current method.

## Final calibration

Both folders combined with the chosen model (`20261211_final/`):

```
python deploy/calibration/calibrate.py data/calibration/20261206 data/calibration/20261209_17.318mm \
    --square-mm 17.318 --fix-aspect --out results/calibration/20261211_final
```

| | Final | Range of the two sessions (current detection, fx = fy) |
|---|---|---|
| RMS | 0.151 px | 0.139–0.161 px |
| f | 638.85 ± 0.50 px | 638.09–639.53 px |
| cx, cy | 415.67, 299.95 px | 415.44–416.06, 299.81–300.44 px |
| k3 | +0.3990 | +0.222 to +0.423 |
| Distortion shift max / mean | 11.6 / 5.6 px | 9.6–12.4 / 5.2–5.6 px |
| Corners in the bottom third | 7, 7, 19, 8 | — |

- Every value lies between the sessions. That is likely but not guaranteed for a joint fit, which weights each session by how much its views constrain each parameter, not by frame count: k3 lands near the 2026-12-09 value because only those frames reach the image corners, where k3 matters.
- The ± values are about 1/√2 of a single session's (twice the views).
- **What the numbers say about the camera:** f ≈ 2.86 mm. The optical axis meets the sensor about (25, −36) µm, roughly 0.04 mm, from its centre, a normal tolerance for a small module. The diagonal field of view matches the module's nominal 77°. Tangential terms of about 0.002 mean the lens sits nearly parallel to the sensor.

## Consequences for the pipeline

- **No image undistortion.** The lens moves points by at most 11.6 px at 820 px width (mean 5.6 px), i.e. at most about 3.6 px at the segmentation model's 256-pixel input (mean about 1.7 px), below its 8-pixel feature grid. Undistorting every frame would cost CPU and would have to be repeated identically in training. The post-processing node will undistort only object points (`cv::undistortPoints`).
- **The camera mount may move between sessions; the lens may not.** The intrinsics do not depend on where the camera stands. The camera-to-table pose will be measured at the start of each session that measures positions. Touching the lens (focus), or changing the sensor mode, the output size or `flip_method`, requires a new calibration.

## Limits

- The bottom image corners still have few board corners (7 and 8 in the outer regions); distortion there relies more on the model than on data.
- The model's ± values understate the real uncertainty; use the session spread.

## Folders

| Folder | Content |
|---|---|
| `20261211_final/` | **Calibration in use**: both sessions, fx = fy, current detection |
| `20261211_comparisons/full/`, `fix_aspect/`, `fix_aspect_k3/` | Model variants on the 2026-12-09 frames (`calibration.json`, `camera_info.yaml`) |
| `20261211_comparisons/1206_redetect/` | 2026-12-06 frames with the current detection, fx = fy |
| `20261209_17.318mm/` | 2026-12-09 session, full model (history; replaced by `20261211_final/`) |
| `20261206/` | 2026-12-06 session, old detection, full model (history) |

Each run folder has `camera_info.yaml` (ROS camera_info format) and `calibration.json` (all values, per-view errors, view tilts and distances, coverage, frame hashes). The `undistort_check.png` images of the comparison runs are not committed; `calibrate.py` recreates them from the frames.

To reproduce the comparison runs:

```
D6=data/calibration/20261206
D9=data/calibration/20261209_17.318mm
C=results/calibration/20261211_comparisons
python deploy/calibration/calibrate.py $D9 --out $C/full
python deploy/calibration/calibrate.py $D9 --fix-aspect --out $C/fix_aspect
python deploy/calibration/calibrate.py $D9 --fix-aspect --fix-k3 --out $C/fix_aspect_k3
python deploy/calibration/calibrate.py $D6 --square-mm 17.318 --fix-aspect --out $C/1206_redetect
```
