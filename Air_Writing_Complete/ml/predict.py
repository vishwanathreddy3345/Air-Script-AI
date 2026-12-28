"""Offline prediction utility; browser app uses the verified ONNX export.

Usage: python3 ml/predict.py path/to/image.png
Accepts any image; dark-ink-on-light images are inverted automatically to match EMNIST (white ink on black).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import CharacterCNN
from character_image import preprocess

MODEL_DIR = Path(__file__).resolve().parent / "models" / "character_cnn"
_model = None
_mapping = None


def load():
    global _model, _mapping
    if _model is None:
        _model = CharacterCNN()
        _model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu")["state_dict"])
        _model.eval()
        _mapping = json.loads((MODEL_DIR / "class_mapping.json").read_text())["label_to_char"]
    return _model, _mapping


def to_input(img) -> np.ndarray:
    """PIL image, path or 28x28 array in [0,1] -> float32 (28,28), white ink on black."""
    if isinstance(img, np.ndarray):
        if img.shape != (28, 28) or not np.isfinite(img).all() or img.min() < 0 or img.max() > 1:
            raise ValueError("Expected normalized finite 28x28 image in 0..1")
        return img.astype(np.float32)
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    # File inputs retain the CLI's automatic polarity convention.
    if np.asarray(img.convert("L")).mean() <= 127.5:
        from PIL import ImageOps
        img = ImageOps.invert(img.convert("RGB"))
    result = preprocess(img)
    if result is None:
        raise ValueError("Empty character image")
    return result


@torch.no_grad()
def predict(img, top_k: int = 3) -> dict:
    if not 1 <= top_k <= 62:
        raise ValueError("top_k must be between 1 and 62")
    model, mapping = load()
    x = torch.from_numpy(to_input(img)).view(1, 1, 28, 28)
    p = torch.softmax(model(x), 1)[0]
    conf, idx = p.topk(top_k)
    top = [{"character": mapping[str(int(i))], "class_index": int(i), "confidence": round(float(c), 4)} for c, i in zip(conf, idx)]
    return {**top[0], "top3": top}


if __name__ == "__main__":
    print(json.dumps(predict(sys.argv[1]), indent=2))
