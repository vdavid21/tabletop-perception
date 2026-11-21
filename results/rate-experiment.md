# Rate experiment

Measuring rate with mean and max duration of conversion, preprocessing, inference, mask, overlay and age with the following setups:

| Step | Overlay            | Foxglove  | Rate         |
|-----:|--------------------|-----------|--------------|
|    1 | Off                | Stopped   | 29.2–30.0 Hz |
|    2 | On                 | Stopped   | 29.2–30.0 Hz |
|    3 | On                 | Connected | 24.2–28.6 Hz |
|    4 | Off, queue depth 5 | Stopped   | 29.8–30.0 Hz |

Notes:

- Step 4 temporarily changed the subscription queue depth (`LATEST_FRAME_QOS`) from 1 to 5. No difference is expected: the node handles a frame in about 17 ms, well within the 33 ms between frames at 30 fps, so the queue never fills.
- Step 3 is the only setup below 30 Hz. The mean time per frame (about 25 ms: preprocess 13.2, overlay 6.8, inference 2.9, mask 1.7, convert 0.5) is still under 33 ms, but the maxima add up to more than 33 ms. The likely cause is Foxglove adding CPU load, so some frames take too long and get dropped, rather than the node being too slow on average.

Age shows how old the camera frame is when its mask goes out. The camera node takes the timestamp right after `cap.read()` returns, and the segmentation node measures age right after publishing the mask. What age includes and what it does not:

| Included | Not included |
|----------|--------------|
| Converting the frame to a ROS message in the camera node | Everything up to `cap.read()` returning: exposure, image processing, the GStreamer pipeline, and the read itself |
| Moving the image from the camera node to the segmentation node | The overlay, which is published after the mask |
| Waiting in the queue | Anything after publishing, such as a subscriber receiving the mask |
| convert, preprocess, inference, mask | |

In step 1 the four stages add up to about 17.4 ms against an age of about 20.0 ms, leaving about 2.6 ms for the camera node's conversion, transport and queueing.

Step 1:
[INFO] [1795287474.118312090] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.6/13.3  inference 2.8/2.9  mask 1.6/1.7  overlay 0.1/0.2  age 20.2/20.9
[INFO] [1795287479.118573724] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/14.3  inference 2.8/3.0  mask 1.7/1.8  overlay 0.1/0.1  age 20.4/22.1
[INFO] [1795287484.151715539] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.2  inference 2.8/3.0  mask 1.7/1.8  overlay 0.1/0.2  age 20.3/21.2
[INFO] [1795287489.184738576] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/13.0  inference 2.8/3.0  mask 1.6/1.7  overlay 0.1/0.2  age 20.2/20.9
[INFO] [1795287494.185150322] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/13.5  inference 2.8/2.9  mask 1.6/1.8  overlay 0.1/0.2  age 20.0/20.9
[INFO] [1795287499.218362311] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/12.6  inference 2.8/2.9  mask 1.6/1.7  overlay 0.1/0.2  age 20.0/20.2
[INFO] [1795287504.251545828] [segmentation.segmentation_node]: 29.60 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/12.6  inference 2.8/2.9  mask 1.6/1.7  overlay 0.1/0.1  age 20.0/20.3
[INFO] [1795287509.284839373] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/12.6  inference 2.8/3.1  mask 1.6/1.7  overlay 0.1/0.2  age 19.9/20.3
[INFO] [1795287514.318431045] [segmentation.segmentation_node]: 29.20 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/13.0  inference 2.8/2.9  mask 1.6/1.9  overlay 0.1/0.2  age 20.0/21.2

Step 2:

[INFO] [1795287987.257174898] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/12.6  inference 2.8/2.9  mask 1.6/1.7  overlay 5.6/5.7  age 19.9/20.2
[INFO] [1795287992.290445681] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.7  preprocess 12.7/13.4  inference 2.8/3.1  mask 1.6/1.8  overlay 5.8/6.5  age 20.4/21.8
[INFO] [1795287997.290657697] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/12.9  inference 2.8/3.0  mask 1.6/2.4  overlay 5.6/6.4  age 20.0/21.8
[INFO] [1795288002.290858388] [segmentation.segmentation_node]: 29.40 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.4  inference 2.8/2.9  mask 1.6/2.8  overlay 5.7/6.6  age 20.2/21.9
[INFO] [1795288007.324768973] [segmentation.segmentation_node]: 29.20 Hz  [ms mean/max]  convert 0.5/0.9  preprocess 12.6/13.9  inference 2.8/2.9  mask 1.6/2.5  overlay 5.7/6.7  age 20.3/21.6
[INFO] [1795288012.357915895] [segmentation.segmentation_node]: 29.40 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.3  inference 2.8/2.9  mask 1.6/2.1  overlay 5.7/6.4  age 20.2/21.2
[INFO] [1795288017.390703197] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.1  inference 2.8/2.9  mask 1.6/1.8  overlay 5.7/6.1  age 20.1/20.7
[INFO] [1795288022.423969072] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.6/13.1  inference 2.8/2.9  mask 1.6/1.7  overlay 5.7/6.1  age 20.1/21.0
[INFO] [1795288027.423998352] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.7  preprocess 12.6/15.2  inference 2.8/3.0  mask 1.6/1.9  overlay 5.7/6.2  age 20.2/22.8

Step 3:

[INFO] [1795288272.227573968] [segmentation.segmentation_node]: 26.39 Hz  [ms mean/max]  convert 0.5/1.4  preprocess 13.0/16.0  inference 3.0/4.0  mask 1.7/3.9  overlay 6.7/11.3  age 21.4/25.4
[INFO] [1795288277.230509143] [segmentation.segmentation_node]: 26.99 Hz  [ms mean/max]  convert 0.5/1.3  preprocess 13.1/16.3  inference 2.9/3.9  mask 1.7/2.6  overlay 6.7/9.5  age 21.3/27.3
[INFO] [1795288282.262052361] [segmentation.segmentation_node]: 28.62 Hz  [ms mean/max]  convert 0.5/1.6  preprocess 13.3/16.1  inference 2.9/4.9  mask 1.7/2.8  overlay 6.9/9.1  age 21.6/26.5
[INFO] [1795288287.292862860] [segmentation.segmentation_node]: 27.23 Hz  [ms mean/max]  convert 0.5/0.9  preprocess 13.1/16.3  inference 2.9/4.2  mask 1.7/2.6  overlay 6.8/8.9  age 21.2/25.3
[INFO] [1795288292.324845068] [segmentation.segmentation_node]: 26.63 Hz  [ms mean/max]  convert 0.5/1.4  preprocess 13.2/16.4  inference 2.9/3.9  mask 1.7/2.5  overlay 6.7/8.1  age 21.3/26.0
[INFO] [1795288297.361992042] [segmentation.segmentation_node]: 25.02 Hz  [ms mean/max]  convert 0.5/1.0  preprocess 13.2/16.4  inference 2.9/4.2  mask 1.7/3.4  overlay 6.8/9.1  age 21.5/26.6
[INFO] [1795288302.392949494] [segmentation.segmentation_node]: 26.24 Hz  [ms mean/max]  convert 0.5/1.4  preprocess 13.3/17.6  inference 2.9/4.6  mask 1.6/3.1  overlay 6.9/8.8  age 21.5/25.8
[INFO] [1795288307.393610739] [segmentation.segmentation_node]: 24.20 Hz  [ms mean/max]  convert 0.5/1.1  preprocess 13.3/15.9  inference 2.9/3.8  mask 1.6/2.5  overlay 6.8/9.3  age 21.5/25.3

Step 4:

[INFO] [1795289019.918516789] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/14.9  inference 2.8/3.2  mask 1.6/2.0  overlay 0.1/0.1  age 20.3/22.7
[INFO] [1795289024.918789284] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.6/13.0  inference 2.8/3.3  mask 1.6/1.8  overlay 0.1/0.2  age 20.2/21.0
[INFO] [1795289029.952104066] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.0  inference 2.8/3.3  mask 1.6/1.9  overlay 0.1/0.1  age 20.3/21.0
[INFO] [1795289034.985828300] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.5  preprocess 12.5/13.4  inference 2.8/3.0  mask 1.6/1.8  overlay 0.1/0.2  age 20.1/21.4
[INFO] [1795289040.018432747] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.6/13.8  inference 2.8/3.0  mask 1.6/1.8  overlay 0.1/0.2  age 20.2/21.4
[INFO] [1795289045.051803351] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.4/0.6  preprocess 12.6/14.0  inference 2.8/3.0  mask 1.6/1.7  overlay 0.1/0.2  age 20.2/22.1
[INFO] [1795289050.084575570] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/13.5  inference 2.8/3.2  mask 1.6/1.7  overlay 0.1/0.2  age 19.9/21.1
[INFO] [1795289055.084673235] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/12.6  inference 2.8/2.9  mask 1.6/2.5  overlay 0.1/0.1  age 19.8/20.8
[INFO] [1795289060.084734159] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.4/0.5  preprocess 12.5/12.5  inference 2.8/2.8  mask 1.5/2.4  overlay 0.1/0.1  age 19.7/20.6
