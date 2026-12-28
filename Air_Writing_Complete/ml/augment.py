"""Training-time augmentation for 28x28 character images (Phase 2 prep; used in Phase 3).

Applied on the fly to copies - original samples are never modified.
Ranges are deliberately small so character identity is preserved
(e.g. no flips, which would turn 'b' into 'd').
"""
from __future__ import annotations
import numpy as np
from PIL import Image

CONFIG = {
    "rotation_deg": 10.0,      # +/- degrees
    "translate_px": 2.0,       # +/- pixels on each axis
    "scale": (0.9, 1.1),
    "brightness": 0.15,        # +/- additive shift
    "contrast": (0.85, 1.15),  # multiplicative around mean
}


def augment(img: np.ndarray, rng: np.random.Generator, cfg: dict = CONFIG) -> np.ndarray:
    """img: float32 (28, 28) in [0, 1]. Returns an augmented copy in [0, 1]."""
    angle = rng.uniform(-cfg["rotation_deg"], cfg["rotation_deg"])
    tx, ty = rng.uniform(-cfg["translate_px"], cfg["translate_px"], 2)
    s = rng.uniform(*cfg["scale"])
    a = np.deg2rad(angle)
    cos, sin = np.cos(a) / s, np.sin(a) / s
    cx = cy = 13.5
    # Inverse affine (output -> input) for PIL.
    m = (cos, sin, cx - cos * cx - sin * cy - tx, -sin, cos, cy + sin * cx - cos * cy - ty)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    out = np.asarray(pil.transform((28, 28), Image.AFFINE, m, resample=Image.BILINEAR, fillcolor=0), dtype=np.float32) / 255.0
    c = rng.uniform(*cfg["contrast"])
    out = (out - out.mean()) * c + out.mean() + rng.uniform(-cfg["brightness"], cfg["brightness"])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def augment_batch(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.stack([augment(x, rng) for x in batch])
