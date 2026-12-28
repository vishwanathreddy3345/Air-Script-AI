# Air Writing Recognition System

For the **complete ZIP with datasets**, start with `COMPLETE_DOWNLOAD.md`.
That edition includes the raw archive, extracted ByClass data, processed arrays,
and a preconfigured local ONNX model; older source-only archive exclusions below
do not apply to that edition.

Write a single letter or digit using a webcam and a thumb–index pinch. MediaPipe tracks one hand; the canvas accumulates separate strokes; the actual Phase 3 CharacterCNN recognizes the completed drawing locally with ONNX Runtime Web. Camera images and drawings are not uploaded.

## Features and architecture

- Mirrored live camera with landmarks, Start/Stop/Restart, Clear Canvas, hand and pen status.
- Smoothed multi-stroke writing and configurable 0.3–3 second completion pause (default 0.9).
- Character, model probability and three alternatives; empty images produce no prediction.
- Revision guards discard stale results and late camera startup; tracking errors release the camera.
- Upright dark-ink canvas → actual ink crop → area-weighted resize within 20 pixels → mass-centered 28×28 white-on-black float32 → CNN → 62 logits → softmax.
- React 19, TypeScript, TanStack Start, Vite, Tailwind, MediaPipe Tasks Vision and ONNX Runtime Web; Python/NumPy/Pillow/PyTorch for offline ML.

There is **no FastAPI service, prediction HTTP endpoint or WebSocket**. Application recognition uses `predictCharacter(Float32Array)` inside the browser. The Python CLI is an offline utility, not the app's prediction service. Runtime/model downloads require internet. The app's current build uses `@lovable.dev/vite-tanstack-config`; default ONNX delivery uses a Lovable asset URL. It is **not a completely Lovable-free project**. Local model serving below removes model-host dependence, not build-tool dependence.

## Local installation (Windows PowerShell)

Install Node.js 22+ and Python 3.11+; open a terminal in the extracted source directory. The source archive includes weights and a verified ONNX file under `models/`, but not dependencies or dataset arrays.

```powershell
npm install
$env:VITE_CHARACTER_MODEL_URL="/character_cnn.onnx"
Copy-Item models/character_cnn.onnx public/character_cnn.onnx
npm run dev -- --host 127.0.0.1 --port 8080
```

Open `http://localhost:8080`. Camera access needs localhost or HTTPS and browser permission. If using the repository instead of the delivered archive, export the ONNX file as below before copying. Without the override, the app fetches its hosted model asset, which may not resolve on local hosting.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ml/requirements.txt
python ml/export_browser.py --output public/character_cnn.onnx
```

Set the environment variable before starting Vite. Export verifies 64 PyTorch/ONNX cases and the expected model digest. Linux/macOS equivalent: `python3 -m venv .venv`, `source .venv/bin/activate`, `export VITE_CHARACTER_MODEL_URL=/character_cnn.onnx`.

```powershell
npm test
python -m unittest discover -s ml -p "test_*.py" -v
npm run build
npm run preview
```

The default deployment build targets Cloudflare; local production deployment may require configuring the appropriate adapter in the existing build wrapper. Windows installation and production deployment commands are documented but not executed in this Linux sandbox. The development preview, tests and model export were executed.

## Use

Start Camera, show one hand, pinch thumb/index and move to draw. Release between strokes and finish before the completion pause expires. Wait for the result. **Clear Canvas between separate characters**; automatic clearing is intentionally not implemented. Stop Camera releases capture; Stop also cancels an in-progress connection. Allow permission or release the camera from another application if startup fails. Clear and draw again after prediction errors.

## Dataset and training

Official [NIST EMNIST ByClass](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip): 814,255 samples, 62 labels (0–9, A–Z, a–z). Native data is transposed into upright white-on-black 28×28 images and normalized to 0–1. Official train/test are pooled and re-split into 651,377 training / 81,422 validation / 81,456 test samples with seed 42, stratification and exact-duplicate grouping to prevent leakage. This is **not the official EMNIST test benchmark split**. Fourteen duplicate groups exist; nine have conflicting labels. Full provenance and checks are in `ml/data/metadata/dataset_manifest.json`.

```powershell
python ml/prepare_dataset.py
python ml/train.py
python ml/evaluate.py
python ml/predict.py path\to\character.png
```

Raw/processed data is excluded from source control and regenerated; budget over 560 MB download plus several GB RAM/disk for float32 arrays. Preparation reuses a verified ZIP offline. Training is CPU-oriented, random 217,000-sample epochs, Adam, 24 epochs maximum. Saved training took 9,214 seconds and reached the cap without early stopping. Retraining/evaluating overwrites model/report files; do not do this merely to run the application. Do not add evaluation samples to training.

Weights: `ml/models/character_cnn/best_model.pt` (838,174 parameters). Mapping, metadata, history, evaluation and export report are adjacent. Delivered browser model: `models/character_cnn.onnx`. Export: `python ml/export_browser.py --output <destination>`. NumPy input to Python `predict()` is already-normalized 28×28 white-on-black; file input uses crop/centering and automatic polarity. Blank and invalid inputs are rejected.

## Actual verification and limitations

- Final automated suite: **27 JavaScript tests + 7 Python tests passed**. Camera/landmark unit tests use mocks; they are not physical hardware evaluations.
- Actual model export rerun: 64/64 matching top predictions, max logit error 0.000009537.
- Saved Phase 3 held-out accuracy: **86.4749% of 81,456** EMNIST samples, top-three 99.0658%, macro F1 71.9002%; not rerun in Phase 5.
- Synthetic Arial canvas run: 45/62 exact matches after area resize, versus 40/62 before. Not air-writing accuracy and not a representative handwriting benchmark.
- **Real finger-written webcam samples: 0; accuracy unknown.** Two simulated straight-line drawings exercised the actual canvas/CNN and predicted lowercase `l` rather than intended `1`, at about 53% probability.
- One sandbox run: model initialization 1,034 ms; inference median 1.4 ms/p95 4.2 ms; preprocessing median 6.05 ms/p95 17.5 ms. Software-GPU tracking on synthetic camera frames was slow (median 623.8 ms); physical-device performance is unknown. No quality-for-speed model change was made.
- Similar shapes (0/O, 1/l/I, upper/lowercase pairs), class imbalance, uniform canvas stroke thickness and handwriting-to-airwriting domain shift limit recognition. Confidence is a model probability, not guaranteed correctness.
- Real hand position/lighting/fast/slow-motion checks remain pending. No accuracy improvement on real writers is claimed, and no additional dataset/training is invented.
- Supply-chain scan had no findings; no deep-scan results were available. Run a scan from the Security tab; this is not a security assurance.

See `ml/reports/phase5_completion_report.md`, raw Phase 5 JSON records and `ml/reports/real_world_evaluation.csv` for results and the empty collection worksheet. No dashboards, history or extra menus were added.

## Project structure

```text
src/routes/                 TanStack page, root and metadata
src/components/AirWriter*   Camera, drawing, recognition UI and regression tests
src/lib/hand-geometry*      Pixel-space pinch and mirrored crop mapping
src/lib/character-image*    Canvas preprocessing and class decoding
src/lib/character-recognition* Cached verified ONNX session and tests
src/assets/                 Hosted model pointer
src/test/                   Routing test and setup
ml/prepare_dataset.py       NIST acquisition and leak-free split generation
ml/character_image.py       Python file-image preprocessing
ml/model.py, train.py, evaluate.py, predict.py, export_browser.py
ml/test_phase5.py, requirements.txt
ml/models/character_cnn/    Actual checkpoint, metadata and reports
ml/data/metadata/           Provenance, mapping and split manifest
ml/reports/                 Visual reports, measured results and evaluation worksheet
```
