# Phase 5 — Final testing and reliability report

Date: November 12, 2026 UTC. Approved reliability work is implemented; physical evaluation remains blocked. No fabricated accuracy, screenshots or writer samples are included.

## A. Implemented features
Preserved camera/drawing/recognition UI and independent Phase 3 weights. Added late-start cleanup, playback guards, cancellable camera connection, tracking-error resource release, pixel-space pinch hysteresis, mirrored camera crop mapping, duplicate-video-frame skipping, conditional overlay resizing and interruption-safe separate strokes. Clear between separate characters remains required.

Area-weighted downsampling replaces point sampling after a regression reproduced disappearance of a thin detached mark. Python file prediction follows the same ink crop/aspect/mass-center contract; already normalized training tensors are unchanged. Dataset cache validation no longer requires network HEAD; unknown download size is accepted with ZIP integrity/member validation. Local model URL override and configurable export output support local serving with the original integrity hash. No architecture replacement, dependency update, backend, WebSocket or retraining was added.

## B. Actual test results
- Baseline: 9 JavaScript tests passed.
- Final: 27 JavaScript tests in five files and 7 Python unittest cases passed; zero final failures.
- Regression initially failed: thin detached mark vanished (0 active center pixels). Passed after area resizing.
- Intermediate type errors in test stream typing and environment property access were corrected; latest preview build is OK.
- Camera Start/Stop/Restart and Clear verified in Chromium with a synthetic camera; desktop 1280×1800, supplied 763×495 and mobile 390×844 inspected, no horizontal overflow. No page errors in the model/camera check.
- Actual ONNX export rerun: 64/64 PyTorch top-one matches; max absolute logit error 0.000009537, unchanged SHA-256 383f7773e5badf7d12ac644124e4a40af80695de639e95b00fbcfb245fddb7da.
- Two simulated landmark drawings went through the real stroke renderer, pause and CNN and read back from the UI. Both intended straight-line `1` samples predicted lowercase `l`, 53.1% and 53.0%. These are recorded failures on synthetic drawings, not camera-writing evaluations.
- Browser instrumentation needed two corrections to reach the live landmarker; the final flow passed. These earlier harness failures are not product accuracy results.
- Backend/WebSocket endpoint tests: not applicable (neither exists).
- Full dataset regeneration, full held-out reevaluation, Windows installation and production deployment were not rerun.

## C. Recognition accuracy on the held-out dataset
Saved Phase 3 evaluation (not freshly rerun): 81,456 EMNIST samples, 86.4749066981% top-one, 99.0657532901% top-three, macro F1 71.9001634466%. Official train/test were pooled and independently re-split with duplicate groups kept together; this is not the official benchmark test split. Training capped at epoch 24. Pen-on-paper accuracy does not establish air-writing accuracy.

## D. Real air-written samples
Completed: **0**. Accuracy: **unknown**, not 0%. Hardware/writer absent. All 62 expected classes have empty rows in real_world_evaluation.csv; blanks are not failed predictions. No claim about different lighting, hand position or motion speed is verified.

Synthetic Arial canvas comparison: baseline 40/62 exact matches, final 45/62. Same font, size and source image positions, real trained model; this small deterministic set is not representative handwriting or air-writing accuracy. Changed predictions were 1→1 (previously I), 6→6 (8), 9→9 (g), V→V (W), g→g (B). Real-writer improvements remain unmeasured. No training/test contamination occurred.

## E. Performance measurements
Single Linux headless Chromium run, software GPU, simulated camera, internet model/runtime loading:
- Final model download/integrity/runtime/session initialization: 1,034.2 ms (baseline 1,161.7 ms; network/cache variance, not a claimed optimization).
- Final CNN inference: median 1.4 ms, p95 4.2 ms, 62 calls. Model unchanged.
- Final preprocessing: median 6.05 ms, p95 17.5 ms; footprint averaging does more work to preserve small marks. Recognition remains once per completed drawing.
- JavaScript heap snapshot: 12,863,998 bytes; not total process/WASM/GPU memory, not a leak test.
- Actual MediaPipe detectForVideo on 13 synthetic-camera frames with no real hand: median 623.8 ms, range 481.3–704.9 ms. Software GPU is slow; real-device performance unknown. No model-quality trade-off or accelerated hardware claim.
- Duplicate frames and overlay allocations avoided; no controlled before/after tracking throughput improvement claimed.

## F. Remaining limitations and audit boundaries
Camera permission and physical testing still required. Short loss splits paths; long loss finalizes after six unique video frames. Clear is required between characters. Uniform 8-pixel strokes, small/incomplete writing and EMNIST domain shift can affect quality. Identical case/digit shapes and class imbalance remain. Dedicated air-writing data should be considered only after documented real-writer error collection; none was collected or retrained here.

No deep security scan result was available. Supply-chain results dated November 12 reported no findings; run a scan from the Security tab. Do not interpret this as a security assurance.

The workspace still uses Lovable's TanStack build wrapper and optional error reporting; hosted model delivery defaults to a Lovable pointer. Local exported model serving is supported, but fully Lovable-free delivery is not achieved. Source archive discloses this and retains working framework files. Runtime CDN access remains needed. No unused shared UI packages were removed without evidence that removing them was safe/necessary.

## G. Run locally
See README for Windows PowerShell installation, export and usage. In the delivered source folder:

```powershell
npm install
Copy-Item models/character_cnn.onnx public/character_cnn.onnx
$env:VITE_CHARACTER_MODEL_URL="/character_cnn.onnx"
npm run dev -- --host 127.0.0.1 --port 8080
```

Tests: `npm test`; `python -m unittest discover -s ml -p "test_*.py" -v` after installing ml/requirements.txt. Export verified in Linux: `python ml/export_browser.py --output <path>`. Raw/processed datasets are excluded and regenerated via `python ml/prepare_dataset.py`.

## Deliverables and evaluation procedure
Source ZIP contains complete app/ML source, checkpoint, independently exported verified ONNX, README, model/dataset metadata, raw synthetic result records, evaluation worksheet, project structure and screenshots. Excludes repository metadata at every depth, dependencies, generated output and raw/processed datasets. Screenshots show the actual application with simulated camera; recognized screenshot also uses simulated landmarks but real CNN predictions.

For physical evaluation: draw each of 62 characters with actual pinches, wait for recognition and record expected/predicted/probability/correct plus writer, lighting and distance; clear each time. Repeat ambiguous pairs with multiple writers and slow/fast motion, hand exit/reentry and interruptions. Keep this evaluation separate from training and report actual completed count. Missing hardware cannot be substituted by synthetic accuracy.
