# Complete project download — start here

This edition includes the full app and ML source, actual trained PyTorch weights,
verified ONNX model, official NIST EMNIST ZIP and extracted ByClass files, and
ready-to-use normalized train/validation/test arrays. No dataset download or
training is necessary to run the app. The official ZIP also contains other EMNIST
variants; only ByClass is extracted and prepared for this project.

## Run the webcam app

Install Node.js 22+ (24 LTS preferred). Extract the ZIP to a writable folder, open
a terminal in `Air_Writing_Complete`, then run:

```text
npm install
npm run dev -- --host 127.0.0.1 --port 8080
```

Open **http://localhost:8080** in Chrome or Edge and allow camera access.
The included `.env.local` selects the bundled `public/character_cnn.onnx`; do not
delete it. If your extraction tool hides dotfiles, set
`VITE_CHARACTER_MODEL_URL=/character_cnn.onnx` before starting the app as described
in README. Start Camera, pinch thumb/index to draw, release to finish, and clear
between characters. Python is not needed for the webcam app.

Internet is needed for dependency installation, MediaPipe hand model and runtime
downloads, ONNX WASM runtime and fonts. Camera frames stay in the browser. This is
not a fully offline or Lovable-independent distribution; the existing public
Lovable build package is retained.

## Included data

- `ml/data/raw/emnist_byclass/gzip.zip`: unmodified official NIST archive,
  561,753,746 bytes.
- Same directory: extracted ByClass train/test image and label files and mapping.
- `ml/data/processed/train/{images,labels}.npy`: 651,377 samples.
- `ml/data/processed/validation/{images,labels}.npy`: 81,422 samples.
- `ml/data/processed/test/{images,labels}.npy`: 81,456 samples.
- 814,255 total samples; 62 classes: 0–9, A–Z, a–z.
- Images are upright float32 [N,28,28], white ink on black, 0–1; labels are int64.
- Seed-42 pooled, stratified, duplicate-grouped 80/10/10 split, not the official
  NIST benchmark split. All 11 preparation checks passed again for this package.

Allow at least **5 GB** free disk space for extraction and app dependencies;
Python training dependencies can need several additional GB. Float32 arrays alone
occupy approximately 2.56 GB (decimal). Large files need a ZIP64-compatible
extractor such as current 7-Zip, macOS Archive Utility or Python zipfile.

## Optional Python work

Use Python 3.11 or 3.12 for the simplest native-package installation.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ml/requirements.txt
python -m unittest discover -s ml -p "test_*.py" -v
python ml/predict.py path\to\character.png
```

Linux/macOS:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r ml/requirements.txt
python -m unittest discover -s ml -p 'test_*.py' -v
python ml/predict.py path/to/character.png
```

For CPU-only Linux/Windows, optionally install PyTorch first using
`python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
to avoid large GPU dependency downloads. The pinned requirements then reuse it.

`python ml/prepare_dataset.py` regenerates arrays using the included ZIP without
redownloading. `python ml/train.py` retrains and replaces the saved checkpoint;
`python ml/evaluate.py` replaces evaluation reports. Do not run these just to
start the app. `npm test` runs the app tests.

## Verification and limits

The clean extracted source was installed and started on Linux using Bun and the
included lockfile. The bundled ONNX checksum and real inference were checked.
Windows/macOS installation and physical camera recognition remain unverified.
Real-writer accuracy is unknown; the saved 86.47% EMNIST test accuracy is not
air-writing accuracy. Dependencies and generated builds are deliberately not
included; install dependencies with the commands above. Dataset provenance,
training limitations and previous evaluation reports remain in README and ml/.