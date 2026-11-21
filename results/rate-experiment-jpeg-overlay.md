# Rate experiment: JPEG overlay

Follow-up to [rate-experiment.md](rate-experiment.md), after changing how the overlay is published. The goal is to reduce the effect of viewing the overlay in Foxglove on the inference pipeline, and to stream the overlay to Foxglove in real time, at the cost of some image quality from JPEG compression.

## What changed since the first experiment

- **Overlay format:** the overlay is now JPEG-encoded and published as a `sensor_msgs/CompressedImage` on `overlay/compressed`. It used to be a raw `Image` on `overlay`.
- **Overlay rate:** only every n-th frame gets an overlay (`overlay_every_n`, default 3). It used to be every frame. The mask is still published for every frame.
- **New parameters:** `overlay_every_n` (default 3) and `overlay_jpeg_quality` (default 80, range 1–100). The startup log line now shows both.
- **Meaning of the `overlay` timing:** it is only recorded on frames that publish an overlay, and it includes JPEG encoding. So it is the cost of one overlay, not the average cost per frame, and it can't be compared directly with the 5.7–6.8 ms in the first experiment. The average cost per frame is roughly the logged overlay time divided by `overlay_every_n`.
- **Unchanged:** age is still measured right after the mask is published, so the overlay is still not included in it.

## Setups

| Step | Overlay | Every n | JPEG quality | Foxglove  | Rate         |
|-----:|---------|--------:|-------------:|-----------|--------------|
|    1 | On      |       3 |           80 | Connected | 28.2–30.1 Hz |

## Findings

With Foxglove connected, the per-stage times now match the run without overlay or Foxglove (preprocess 12.5 ms, inference 2.8 ms), and the rate stays at 28.2–30.1 Hz, against 24.2–28.6 Hz before. One JPEG overlay takes longer than the raw overlay did (10.1 ms against 5.7–6.8 ms), but only every 3rd frame gets one, so it averages about 3.4 ms per frame. On a frame that gets an overlay, the node's work adds up to about 27.5 ms (convert, preprocess, inference, mask, overlay), under the 33 ms between frames at 30 fps. The worst cases come close to 33 ms, which explains the occasional dips below 30 Hz. The overlay reaches Foxglove at about 10 Hz.

[INFO] [1795299087.093151215] [segmentation.segmentation_node]: 29.07 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.5/13.3  inference 2.8/3.9  mask 1.6/2.3  age 20.3/22.1  overlay 10.2/10.7
[INFO] [1795299092.093253148] [segmentation.segmentation_node]: 28.80 Hz  [ms mean/max]  convert 0.5/1.0  preprocess 12.5/13.3  inference 2.8/3.0  mask 1.6/2.3  age 20.1/21.6  overlay 10.1/10.2
[INFO] [1795299097.136203466] [segmentation.segmentation_node]: 28.16 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/13.4  inference 2.8/3.0  mask 1.6/2.3  age 20.1/21.3  overlay 10.1/10.2
[INFO] [1795299102.159660621] [segmentation.segmentation_node]: 30.06 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.4/12.5  inference 2.8/2.8  mask 1.6/1.6  age 19.8/20.2  overlay 10.0/10.1
[INFO] [1795299107.159753496] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.4/12.5  inference 2.8/2.9  mask 1.6/2.1  age 20.0/20.5  overlay 10.0/10.2
[INFO] [1795299112.169975298] [segmentation.segmentation_node]: 29.74 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/12.5  inference 2.8/2.9  mask 1.6/2.3  age 20.1/20.6  overlay 10.1/10.8
[INFO] [1795299117.203432633] [segmentation.segmentation_node]: 29.20 Hz  [ms mean/max]  convert 0.5/0.7  preprocess 12.5/13.7  inference 2.8/3.0  mask 1.6/2.2  age 20.1/21.8  overlay 10.1/10.3
[INFO] [1795299122.226624459] [segmentation.segmentation_node]: 29.66 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.5/12.6  inference 2.8/2.9  mask 1.6/2.4  age 20.1/21.0  overlay 10.1/10.2
[INFO] [1795299127.270182161] [segmentation.segmentation_node]: 29.94 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.7/15.5  inference 2.8/3.4  mask 1.6/2.0  age 20.5/23.9  overlay 10.2/10.5
[INFO] [1795299132.303186287] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/13.8  inference 2.8/2.9  mask 1.6/1.7  age 20.1/21.6  overlay 10.1/10.5
