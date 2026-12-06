## Measurements

The goal is to measure the latency and energy consumption with and without CUDA Graphs, both with dynamic and pinned clocks. The steps are:

| Step | State | What | Result folder |
|--    |--     |--    |--            |
| 1 | Dynamic | Idle, then trtexec without CUDA Graphs | `dyn_plain` |
| 2 | Dynamic | Pipeline under telemetry | `dyn_pipeline` |
| 3 | Dynamic | Idle, then trtexec with CUDA Graphs | `dyn_graph` |
| — | — | Cool down, then pin clocks with `sudo jetson_clocks` | — |
| 4 | Pinned | Idle, then trtexec without CUDA Graphs | `pin_plain` |
| 5 | Pinned | Pipeline under telemetry | `pin_pipeline` |
| 6 | Pinned | Idle, then trtexec with CUDA Graphs | `pin_graph` |

All measurements are done with the `pet_lraspp_256_fp16.plan` engine in Power Mode 25W.

## Results

### trtexec runs (steps 1, 3, 4, 6)

|                        | `dyn_plain`  | `dyn_graph`  | `pin_plain`  | `pin_graph`  |
|--                      |--            |--            |--            |--            |
| Clocks                 | Dynamic      | Dynamic      | Pinned       | Pinned       |
| CUDA Graphs            | No           | Yes          | No           | Yes          |
| Latency p50            | 2.02 ms      | 1.50 ms      | 1.82 ms      | 1.49 ms      |
| Latency p99            | 2.05 ms      | 1.52 ms      | 1.84 ms      | 1.51 ms      |
| GPU compute p50        | 1.89 ms      | 1.40 ms      | 1.72 ms      | 1.40 ms      |
| Enqueue mean           | 1.28 ms      | 0.015 ms     | 0.92 ms      | 0.009 ms     |
| Throughput             | 528 qps      | 715 qps      | 580 qps      | 715 qps      |
| VDD_IN idle            | 3658 mW      | 3642 mW      | 5416 mW      | 5461 mW      |
| VDD_IN mean            | 9783 mW      | 12476 mW     | 11590 mW     | 12578 mW     |
| VDD_CPU_GPU_CV mean    | 4752 mW      | 5634 mW      | 5128 mW      | 5706 mW      |
| VDD_SOC mean           | 2055 mW      | 3457 mW      | 3288 mW      | 3470 mW      |
| Energy total           | 18.99 mJ/frame | 17.88 mJ/frame | 20.47 mJ/frame | 18.02 mJ/frame |
| Energy marginal¹       | 11.89 mJ/frame | 12.66 mJ/frame | 10.91 mJ/frame | 10.20 mJ/frame |
| GPU clock, steady min² | 894 MHz      | 894 MHz      | 893 MHz      | 894 MHz      |
| Memory (EMC) clock mean | 2134 MHz    | 3190 MHz     | 3199 MHz     | 3199 MHz     |
| Tj start / max         | 44.4 / 54.0 °C | 45.9 / 58.2 °C | 46.0 / 56.1 °C | 48.9 / 58.7 °C |
| Wall, idle             | 5.8–5.9 W    | 5.8–6.0 W    | 8.0–8.2 W    | 8.1–8.3 W    |
| Wall, inference        | 13.1–13.4 W  | 16.0–16.5 W  | 15.2–15.4 W  | 16.5–16.7 W  |

¹ Marginal energy subtracts each state's own idle power. The dynamic idle is lower, so the clock ramp-up gets counted as inference cost. That's why the graph runs look different by this measure (12.7 vs 10.2 mJ) even though their totals are equal (17.9 vs 18.0 mJ). Compare totals across clock states.

² In the dynamic runs the GPU clock starts at 305 MHz and ramps up within the first ~0.6 s, which is the 305 MHz "gpu clock min" in the logs. From then on it holds at about 900 MHz, the same as the pinned runs. The memory clock is different: in `dyn_plain` it stayed at 2133 MHz for the whole run, while the other three runs ran at 3199 MHz.

### Pipeline runs (steps 2, 5)

Node timings are the ranges of the mean values over the extracted log lines.

|                        | `dyn_pipeline` | `pin_pipeline` |
|--                      |--              |--              |
| Clocks                 | Dynamic        | Pinned         |
| Segmentation rate      | 28.2–30.0 Hz   | 29.6–30.0 Hz   |
| Preprocess, mean       | 15.0–15.7 ms   | 12.7 ms        |
| Inference, mean        | 6.2 ms         | 2.9 ms         |
| Mask, mean             | 1.9 ms         | 1.6 ms         |
| Age, mean              | 27.6–28.2 ms   | 20.3–20.5 ms   |
| VDD_IN mean            | 6542 mW        | 7373 mW        |
| GPU clock mean / min   | 305 / 305 MHz  | 910 / 894 MHz  |
| GPU utilization mean   | 15.9 %         | 5.4 %          |
| EMC clock mean         | 3199 MHz       | 3199 MHz       |
| Tj max                 | 49.8 °C        | 51.7 °C        |
| Wall                   | 9.5–9.6 W      | 10.5–10.6 W    |

### Step 1: Dynamic, idle then trtexec without graphs

Command used in the EIBL terminal:

```bash
python scripts/measure_energy.py $P --shapes image:1x3x256x256 --no-cuda-graph --idle-seconds 60 --out $R/dyn_plain
```
where `$P` is the path to the TensorRT engine and `$R` is the results folder.

Source: [edge-inference-benchmark-lab](https://github.com/vdavid21/edge-inference-benchmark-lab/tree/main)

**Logs from the terminal:**
```text
WARNING: GPU clocks not pinned — run `sudo jetson_clocks`

engine    pet_lraspp_256_fp16.plan
power     25W  gpu 306000000 Hz  emc None Hz
run dir   /home/vdavid21/tabletop-perception/results/energy/20261206/dyn_plain

idle baseline, 60s — leave the board alone...
  idle VDD_IN 3658 mW   tj 44.91 C

running trtexec for ~120s under telemetry...

                        value
latency p50             2.02344 ms
latency p99             2.05469 ms
throughput              527.687 qps
inferences              63326

VDD_IN mean             9783.2 mW
VDD_CPU_GPU_CV mean     4752.2 mW
VDD_SOC mean            2054.9 mW
idle VDD_IN             3658.4 mW

energy total            18.9904 mJ/frame
energy marginal         11.889 mJ/frame

tj start / max          44.406 / 54.0 C
gpu clock min           305 MHz  (throttling if below nominal)

wrote /home/vdavid21/tabletop-perception/results/energy/20261206/dyn_plain/result.json
```

**Measured on the wall:**
- P_wall_idle = 5.8 - 5.9 W
- P_wall_inference = 13.1 - 13.4 W

### Step 2: Dynamic, pipeline under telemetry

Start the pipeline in the terminal:

```bash
cd ros2_ws
source install/setup.bash
ros2 launch tabletop_bringup tabletop.launch.py
```
After 1 minute, run the following snippet in the EIBL terminal:

```bash
python - $R/dyn_pipeline <<'EOF'
import json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
from framecost.env import capture
from framecost.telemetry import TegraSampler

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
env = capture(".")
with TegraSampler(interval_ms=100) as t:
    time.sleep(120)
t.to_csv(out / "telemetry.csv")
s = t.summary()
(out / "result.json").write_text(json.dumps({"telemetry": s, "env": env}, indent=2))
for k in ("vdd_in_mean_mw", "gpu_mhz_mean", "gpu_mhz_min", "gpu_util_mean",
          "emc_mhz_mean", "temp_tj_max_c"):
    print(f"{k:<18}{s.get(k)}")
EOF
```

**Logs from the terminal:**
```text
vdd_in_mean_mw    6542.1
gpu_mhz_mean      305.1
gpu_mhz_min       305
gpu_util_mean     15.9
emc_mhz_mean      3199.0
temp_tj_max_c     49.81
```

**Pipeline Logs (extracted):**
```text
[camera_node-1] [INFO] [1796551251.194652668] [camera.camera_node]: published 30.00 Hz, max processing 8.9 ms
[segmentation_node-2] [INFO] [1796551251.354969264] [segmentation.segmentation_node]: 28.21 Hz  [ms mean/max]  convert 0.6/0.9  preprocess 15.7/20.3  inference 6.2/6.9  mask 1.9/3.4  age 28.2/38.1
[camera_node-1] [INFO] [1796551256.228461394] [camera.camera_node]: published 30.00 Hz, max processing 2.7 ms
[segmentation_node-2] [INFO] [1796551256.388320736] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.6/0.9  preprocess 15.0/17.1  inference 6.2/6.5  mask 1.9/2.3  age 27.6/30.1
[camera_node-1] [INFO] [1796551261.228622645] [camera.camera_node]: published 30.00 Hz, max processing 3.2 ms
[segmentation_node-2] [INFO] [1796551261.417885649] [segmentation.segmentation_node]: 28.83 Hz  [ms mean/max]  convert 0.6/0.7  preprocess 15.3/20.5  inference 6.2/6.4  mask 1.9/2.7  age 27.8/33.9
```

**Measured on the wall:**
- P_wall_pipeline = 9.5 - 9.6 W

### Step 3: Dynamic, idle then trtexec with CUDA Graphs

```bash
python scripts/measure_energy.py $P --shapes image:1x3x256x256 --idle-seconds 60 --out $R/dyn_graph
```

**Logs from the terminal:**
```text
  WARNING: GPU clocks not pinned — run `sudo jetson_clocks`
  WARNING: load average 0.65 — close other processes

engine    pet_lraspp_256_fp16.plan
power     25W  gpu 306000000 Hz  emc None Hz
run dir   /home/vdavid21/tabletop-perception/results/energy/20261206/dyn_graph

idle baseline, 60s — leave the board alone...
  idle VDD_IN 3642 mW   tj 46.81 C

running trtexec for ~120s under telemetry...

                        value
latency p50             1.5 ms
latency p99             1.51953 ms
throughput              714.795 qps
inferences              85778

VDD_IN mean             12476.4 mW
VDD_CPU_GPU_CV mean     5634.4 mW
VDD_SOC mean            3457.1 mW
idle VDD_IN             3642.4 mW

energy total            17.8847 mJ/frame
energy marginal         12.6634 mJ/frame

tj start / max          45.906 / 58.16 C
gpu clock min           305 MHz  (throttling if below nominal)

wrote /home/vdavid21/tabletop-perception/results/energy/20261206/dyn_graph/result.json
```

**Measured on the wall:**
- P_wall_idle = 5.8 - 6.0 W
- P_wall_inference = 16.0 - 16.5 W

### Step 4: Pinned, idle then trtexec without graphs

Pin the clocks with `sudo jetson_clocks` and run the following snippet in the EIBL terminal:

```bash
python scripts/measure_energy.py $P --shapes image:1x3x256x256 --no-cuda-graph --idle-seconds 60 --out $R/pin_plain
```

**Logs from the terminal:**
```text
engine    pet_lraspp_256_fp16.plan
power     25W  gpu 918000000 Hz  emc None Hz
run dir   /home/vdavid21/tabletop-perception/results/energy/20261206/pin_plain

idle baseline, 60s — leave the board alone...
  idle VDD_IN 5416 mW   tj 46.5 C

running trtexec for ~120s under telemetry...

                        value
latency p50             1.81641 ms
latency p99             1.83594 ms
throughput              579.766 qps
inferences              69575

VDD_IN mean             11590.1 mW
VDD_CPU_GPU_CV mean     5128.4 mW
VDD_SOC mean            3287.8 mW
idle VDD_IN             5415.8 mW

energy total            20.471 mJ/frame
energy marginal         10.9053 mJ/frame

tj start / max          46.031 / 56.12 C
gpu clock min           893 MHz  (throttling if below nominal)

wrote /home/vdavid21/tabletop-perception/results/energy/20261206/pin_plain/result.json
```

**Measured on the wall:**
- P_wall_idle = 8.0 - 8.2 W
- P_wall_inference = 15.2 - 15.4 W

### Step 5: Pinned, pipeline under telemetry

Start the pipeline in the terminal:

```bash
ros2 launch tabletop_bringup tabletop.launch.py
```
After 1 minute, run the same snippet as step 2, with `pin_pipeline` instead of `dyn_pipeline`
in the EIBL terminal:

```bash
python - $R/pin_pipeline <<'EOF'
import json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
from framecost.env import capture
from framecost.telemetry import TegraSampler

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
env = capture(".")
with TegraSampler(interval_ms=100) as t:
    time.sleep(120)
t.to_csv(out / "telemetry.csv")
s = t.summary()
(out / "result.json").write_text(json.dumps({"telemetry": s, "env": env}, indent=2))
for k in ("vdd_in_mean_mw", "gpu_mhz_mean", "gpu_mhz_min", "gpu_util_mean",
          "emc_mhz_mean", "temp_tj_max_c"):
    print(f"{k:<18}{s.get(k)}")
EOF
```

**Logs from the terminal:**
```text
vdd_in_mean_mw    7372.6
gpu_mhz_mean      910.2
gpu_mhz_min       894
gpu_util_mean     5.4
emc_mhz_mean      3199.0
temp_tj_max_c     51.69
```

**Pipeline Logs (extracted):**
```text
[camera_node-1] [INFO] [1796553012.016049758] [camera.camera_node]: published 30.00 Hz, max processing 1.9 ms
[segmentation_node-2] [INFO] [1796553012.502248510] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.7/13.4  inference 2.9/3.0  mask 1.6/1.8  age 20.5/21.6
[camera_node-1] [INFO] [1796553017.016210027] [camera.camera_node]: published 30.00 Hz, max processing 1.9 ms
[segmentation_node-2] [INFO] [1796553017.535408922] [segmentation.segmentation_node]: 30.00 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.7/13.4  inference 2.9/3.0  mask 1.6/1.8  age 20.4/21.3
[camera_node-1] [INFO] [1796553022.049521745] [camera.camera_node]: published 30.00 Hz, max processing 1.8 ms
[segmentation_node-2] [INFO] [1796553022.568573699] [segmentation.segmentation_node]: 29.60 Hz  [ms mean/max]  convert 0.5/1.0  preprocess 12.7/13.3  inference 2.9/3.1  mask 1.6/2.5  age 20.3/21.6
[camera_node-1] [INFO] [1796553027.082742788] [camera.camera_node]: published 30.00 Hz, max processing 2.7 ms
[segmentation_node-2] [INFO] [1796553027.568621931] [segmentation.segmentation_node]: 29.80 Hz  [ms mean/max]  convert 0.5/0.6  preprocess 12.7/13.5  inference 2.9/3.0  mask 1.6/2.6  age 20.4/21.4
```

**Measured on the wall:**
- P_wall_pipeline = 10.5 - 10.6 W

### Step 6: Pinned, idle then trtexec with CUDA Graphs

```bash
python scripts/measure_energy.py $P --shapes image:1x3x256x256 --idle-seconds 60 --out $R/pin_graph
```

**Logs from the terminal:**
```text
  WARNING: load average 0.95 — close other processes

engine    pet_lraspp_256_fp16.plan
power     25W  gpu 918000000 Hz  emc None Hz
run dir   /home/vdavid21/tabletop-perception/results/energy/20261206/pin_graph

idle baseline, 60s — leave the board alone...
  idle VDD_IN 5461 mW   tj 50.25 C

running trtexec for ~120s under telemetry...

                        value
latency p50             1.49219 ms
latency p99             1.51172 ms
throughput              714.791 qps
inferences              85778

VDD_IN mean             12578.0 mW
VDD_CPU_GPU_CV mean     5706.0 mW
VDD_SOC mean            3470.0 mW
idle VDD_IN             5460.7 mW

energy total            18.0201 mJ/frame
energy marginal         10.1968 mJ/frame

tj start / max          48.875 / 58.69 C
gpu clock min           894 MHz  (throttling if below nominal)

wrote /home/vdavid21/tabletop-perception/results/energy/20261206/pin_graph/result.json
```

**Measured on the wall:**
- P_wall_idle = 8.1 - 8.3 W
- P_wall_inference = 16.5 - 16.7 W
