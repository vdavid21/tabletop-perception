import cv2
import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_model_input(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 S×S×3 -> float32 1×3×S×S, ImageNet-normalised."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD          # broadcasts over last (channel) axis
    x = x.transpose(2, 0, 1)[None]                  # HWC -> 1×C×H×W
    return np.ascontiguousarray(x)


def preprocess(bgr: np.ndarray, size: int = 256,
               interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """Camera frame (BGR uint8 H×W×3, any size) -> model input."""
    resized = cv2.resize(bgr, (size, size), interpolation=interpolation)  # dsize is (w, h)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return to_model_input(rgb)


def preprocess_pil(bgr: np.ndarray, size: int = 256) -> np.ndarray:
    """Camera frame -> model input, resized with Pillow BILINEAR."""
    rgb = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    return to_model_input(np.asarray(resized))
