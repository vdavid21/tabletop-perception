"""Compare Jetson resize methods against the training preprocessing."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tabletop_segmentation.preprocess import (IMAGENET_MEAN, IMAGENET_STD,
                                              preprocess, to_model_input)
from tabletop_segmentation.trt_engine import Engine

try:
    from PIL import Image
except ImportError:
    Image = None

REPO_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_DIR / "models"
PLAN_PATH = MODELS_DIR / "pet_lraspp_256_fp16.plan"
CAMERA_SHAPE = (616, 820, 3)


def to_levels(x, mean, std):
    """Model input (1×3×S×S, normalised) -> RGB brightness levels, S×S×3."""
    return (x[0].transpose(1, 2, 0) * std + mean) * 255.0


def candidates(size):
    methods = {
        "cv2 INTER_LINEAR": lambda bgr: preprocess(bgr, size, cv2.INTER_LINEAR),
        "cv2 INTER_AREA": lambda bgr: preprocess(bgr, size, cv2.INTER_AREA),
    }
    if Image is not None:
        def pil_bilinear(bgr):
            rgb = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
            resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
            return to_model_input(np.asarray(resized))
        methods["PIL BILINEAR"] = pil_bilinear
    return methods


def time_ms(fn, frame, runs=100):
    fn(frame)  # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        fn(frame)
    return (time.perf_counter() - start) * 1000 / runs


def main():
    manifest = json.loads((MODELS_DIR / "parity_reference.json").read_text())
    prep = manifest["preprocessing"]
    size = prep["resize"]["size"][0]
    mean = np.array(prep["mean"], dtype=np.float32)
    std = np.array(prep["std"], dtype=np.float32)
    if not (np.allclose(IMAGENET_MEAN, mean) and np.allclose(IMAGENET_STD, std)):
        raise RuntimeError("preprocess.py constants differ from the manifest")

    with np.load(MODELS_DIR / "parity_reference.npz", allow_pickle=False) as data:
        ref_inputs = data["inputs"]
    with np.load(MODELS_DIR / "preprocess_reference.npz", allow_pickle=False) as data:
        raws = [data[f"image_{i:02d}"] for i in range(len(ref_inputs))]

    # Random pixels: only for timing, at the camera's frame size.
    frame = np.random.default_rng(0).integers(0, 256, CAMERA_SHAPE, dtype=np.uint8)

    model = manifest["model"]
    engine = Engine(PLAN_PATH, model["input_name"], model["output_name"])
    try:
        # The same FP16 engine on the reference inputs, so what we measure
        # is the preprocessing effect alone, not the FP16 effect again.
        ref_classes = np.stack([engine.run(ref[None])[0].argmax(axis=0)
                                for ref in ref_inputs])

        for name, fn in candidates(size).items():
            diffs, classes = [], []
            for raw, ref in zip(raws, ref_inputs):
                x = fn(raw)
                assert x.shape == (1, *ref.shape) and x.dtype == np.float32, name
                diffs.append(np.abs(to_levels(x, mean, std)
                                    - to_levels(ref[None], mean, std)))
                classes.append(engine.run(x)[0].argmax(axis=0))
            diffs = np.stack(diffs)
            changed = int(np.sum(np.stack(classes) != ref_classes))

            print(f"{name:<17} levels off: mean {diffs.mean():5.2f}  "
                  f"max {diffs.max():5.1f}   pixels changing class: "
                  f"{changed:5d} of {ref_classes.size} "
                  f"({changed / ref_classes.size:.3%})   "
                  f"{time_ms(fn, frame):.2f} ms")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
