"""Export the actual Phase 3 weights; verify ONNX/PyTorch numerical parity."""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from model import CharacterCNN

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "ml/models/character_cnn"


def main():
    torch.set_num_threads(2)
    model = CharacterCNN()
    weights = MODEL_DIR / "best_model.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state_dict"])
    model.eval()
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('/tmp/character_cnn.onnx'))
    target = parser.parse_args().output
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), target, input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_error = 0.0
    for x in [np.zeros((1, 1, 28, 28), np.float32), np.ones((1, 1, 28, 28), np.float32),
              *[rng.random((1, 1, 28, 28), dtype=np.float32) for _ in range(62)]]:
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()
        actual = session.run(None, {"image": x})[0]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        assert int(actual.argmax()) == int(expected.argmax())
        max_error = max(max_error, float(np.abs(actual - expected).max()))
    report = {
        "source_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "opset": 17, "input": "float32 [1,1,28,28], white ink on black, 0..1, upright",
        "output": "62 logits in official Phase 3 class order", "parity_cases": 64,
        "max_absolute_logit_error": max_error, "top1_matches": 64,
        "note": "Numerical parity checks, not handwriting or air-writing accuracy.",
    }
    (MODEL_DIR / "browser_export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()