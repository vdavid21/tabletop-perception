"""Compare TensorRT engines against the ONNX Runtime reference from the Mac."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "ros2_ws" / "src" / "tabletop_segmentation"))
from tabletop_segmentation.trt_engine import Engine  # noqa: E402

MODELS_DIR = REPO_DIR / "models"
MANIFEST_PATH = MODELS_DIR / "parity_reference.json"
PARITY_PATH = MODELS_DIR / "parity_reference.npz"
PLANS = {
    "fp32": MODELS_DIR / "pet_lraspp_256_fp32.plan",
    "fp16": MODELS_DIR / "pet_lraspp_256_fp16.plan",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(array: np.ndarray) -> dict:
    data = np.ascontiguousarray(array)
    return {"sha256": hashlib.sha256(data.tobytes()).hexdigest(),
            "shape": list(data.shape), "dtype": str(data.dtype)}


def verify_reference(manifest: dict) -> None:
    # Proves the files arrived intact. It cannot prove the plans were built
    # from this ONNX file; the build logs record that.
    onnx_entry = manifest["model"]["onnx"]
    if sha256_file(MODELS_DIR / onnx_entry["file"]) != onnx_entry["sha256"]:
        raise RuntimeError(f"{onnx_entry['file']}: hash differs from manifest")
    for file_name, expected in manifest["arrays"].items():
        with np.load(MODELS_DIR / file_name, allow_pickle=False) as data:
            if sorted(data.files) != sorted(expected):
                raise RuntimeError(f"{file_name}: keys differ from manifest")
            for key, entry in expected.items():
                if describe(data[key]) != entry:
                    raise RuntimeError(f"{file_name}[{key}] differs from manifest")
    print("reference files match the manifest")


def boundary_mask(classes: np.ndarray) -> np.ndarray:
    """True where any of a pixel's 8 neighbours has a different class."""
    height, width = classes.shape[1:]
    padded = np.pad(classes, ((0, 0), (1, 1), (1, 1)), mode="edge")
    mask = np.zeros(classes.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            neighbour = padded[:, 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            mask |= neighbour != classes
    return mask


def compare(name, engine, inputs, ref_logits, class_names) -> None:
    outputs = np.stack([engine.run(x[None])[0] for x in inputs])
    diff = np.abs(outputs - ref_logits)
    ref_classes = ref_logits.argmax(axis=1)
    changed = outputs.argmax(axis=1) != ref_classes
    n_changed = int(changed.sum())

    print(f"\n{name}")
    print(f"  largest |logit difference|: {diff.max():.2e} "
          f"(largest |reference logit|: {np.abs(ref_logits).max():.1f})")
    print(f"  same class: {1 - n_changed / changed.size:.4%} "
          f"({n_changed} of {changed.size} pixels differ)")
    if n_changed:
        on_boundary = boundary_mask(ref_classes)
        print(f"  changed pixels on a class boundary: "
              f"{on_boundary[changed].mean():.1%} "
              f"(boundary pixels are {on_boundary.mean():.1%} of all pixels)")
        counts = np.bincount(ref_classes[changed], minlength=len(class_names))
        print("  changed pixels by reference class: "
              + ", ".join(f"{c} {n}" for n, c in zip(class_names, counts)))


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    verify_reference(manifest)
    with np.load(PARITY_PATH, allow_pickle=False) as data:
        inputs, ref_logits = data["inputs"], data["logits"]

    model = manifest["model"]
    for name, plan in PLANS.items():
        engine = Engine(plan, model["input_name"], model["output_name"])
        try:
            compare(name, engine, inputs, ref_logits, model["classes"])
        finally:
            engine.close()


if __name__ == "__main__":
    main()
