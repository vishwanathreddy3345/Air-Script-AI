# Phase 4 — Character recognition integration

## Status
Implementation and automated checks complete. Physical webcam evaluation is pending; Phase 5 has not started.

## Model integration
The actual independent Phase 3 CharacterCNN checkpoint loads successfully: 838,174 parameters and 62 classes. No substituted weights, hardcoded guesses, random outputs, or external project files are used. The user approved browser conversion. ONNX opset 17 export has 64/64 matching top predictions against PyTorch; maximum absolute logit difference is 0.000009537. SHA-256 checks verify the downloaded converted weights. One cached ONNX Runtime Web WASM session handles predictions locally.

## Preprocessing
Read the actual 640×480 drawing canvas. Convert RGB to grayscale, invert to white ink on black, find ink boundaries, crop empty margins, preserve proportions while fitting the longer dimension to 20 pixels, bilinearly resample, center by ink mass in 28×28, and normalize to float32 0–1. This matches the Phase 3 model input contract (upright, white ink, [1,1,28,28]); new crop/centering adapts the larger canvas, not a change to trained weights. Blank images return no prediction. No EMNIST transpose is applied to an already upright canvas.

## Prediction interface
There is no prediction HTTP API or Python hosting service. As approved, the frontend invokes `predictCharacter(pixels)` locally. It returns character, class_index, confidence and top3. Only model/runtime files download; camera frames and drawing images are not transmitted. Runtime downloads require internet; errors appear beside recognition status.

## Completion and display
A pinch starts a stroke. Release preserves it and starts a default 0.9-second pause, configurable between 0.3 and 3 seconds. Another pinch cancels the timer and includes the next stroke in the same character. Hand loss finalizes a stroke after the existing six-frame tolerance; stopping the camera finalizes an active stroke. Inference does not run on every camera frame. Clear Canvas resets strokes and predictions; stale inference results are discarded. Clear between separate characters; existing drawings are deliberately preserved rather than automatically erased. The display shows character, probability percentage, status and three alternatives. Probability is not guaranteed correctness.

## Actual sample predictions — synthetic canvas only
The following are real browser CNN predictions from 62 font-rendered canvas glyphs, not webcam samples. All 62 top predictions agree with PyTorch on the same preprocessed pixels. These are functionality/parity checks, not real-world accuracy measurements.

| Input | Prediction | Confidence | Top-three alternatives |
|---|---|---:|---|
| 0 | 0 | 70.7% | 0 70.7%, O 19.2%, Q 4.6% |
| 1 | I | 56.3% | I 56.3%, 1 42.6%, l 0.6% |
| 2 | 2 | 78.3% | 2 78.3%, Z 19.6%, z 1.9% |
| 3 | 3 | 99.6% | 3 99.6%, B 0.4%, g 0.0% |
| 4 | 4 | 81.6% | 4 81.6%, A 17.0%, F 0.6% |
| 5 | 5 | 100.0% | 5 100.0%, E 0.0%, F 0.0% |
| 6 | 8 | 48.1% | 8 48.1%, 6 17.0%, G 9.8% |
| 7 | 7 | 86.9% | 7 86.9%, T 11.3%, t 0.6% |
| 8 | 8 | 94.3% | 8 94.3%, B 2.4%, g 2.3% |
| 9 | g | 61.8% | g 61.8%, 9 35.0%, q 1.5% |
| A | A | 97.9% | A 97.9%, R 1.3%, H 0.3% |
| B | B | 100.0% | B 100.0%, 8 0.0%, b 0.0% |
| C | C | 74.0% | C 74.0%, G 10.7%, E 7.2% |
| D | D | 98.7% | D 98.7%, B 0.8%, 0 0.3% |
| E | E | 100.0% | E 100.0%, F 0.0%, f 0.0% |
| F | F | 94.2% | F 94.2%, f 5.7%, E 0.1% |
| G | G | 99.9% | G 99.9%, 6 0.0%, g 0.0% |
| H | H | 99.8% | H 99.8%, A 0.1%, M 0.0% |
| I | 1 | 53.7% | 1 53.7%, l 29.8%, I 14.5% |
| J | J | 94.8% | J 94.8%, j 4.3%, 3 0.8% |
| K | K | 93.5% | K 93.5%, k 6.5%, X 0.0% |
| L | L | 94.3% | L 94.3%, l 4.1%, 1 0.6% |
| M | M | 98.0% | M 98.0%, m 1.1%, A 0.7% |
| N | N | 87.1% | N 87.1%, M 7.9%, H 3.1% |
| O | 0 | 43.9% | 0 43.9%, Q 18.5%, O 18.2% |
| P | P | 83.3% | P 83.3%, p 12.3%, F 4.2% |
| Q | Q | 63.5% | Q 63.5%, q 17.7%, g 4.2% |
| R | R | 99.1% | R 99.1%, A 0.3%, P 0.2% |
| S | S | 71.0% | S 71.0%, 5 23.0%, s 5.1% |
| T | T | 99.0% | T 99.0%, t 0.5%, I 0.3% |
| U | U | 90.3% | U 90.3%, V 3.8%, u 2.7% |
| V | V | 19.7% | V 19.7%, W 19.6%, Y 19.3% |
| W | W | 57.2% | W 57.2%, M 31.1%, H 4.5% |
| X | X | 90.3% | X 90.3%, x 7.8%, K 0.9% |
| Y | Y | 88.0% | Y 88.0%, y 3.6%, 4 2.6% |
| Z | Z | 97.5% | Z 97.5%, z 2.2%, 2 0.3% |
| a | 2 | 72.8% | 2 72.8%, a 26.1%, Q 0.7% |
| b | b | 85.3% | b 85.3%, B 8.3%, W 2.6% |
| c | G | 47.2% | G 47.2%, C 27.3%, 6 6.8% |
| d | d | 97.5% | d 97.5%, Q 0.8%, a 0.3% |
| e | e | 85.8% | e 85.8%, E 6.0%, B 2.3% |
| f | F | 81.1% | F 81.1%, f 16.0%, t 1.4% |
| g | B | 35.8% | B 35.8%, g 25.2%, 8 24.1% |
| h | h | 94.1% | h 94.1%, n 3.7%, M 0.8% |
| i | i | 60.5% | i 60.5%, j 35.9%, I 0.7% |
| j | j | 44.2% | j 44.2%, J 17.4%, l 15.1% |
| k | k | 55.2% | k 55.2%, K 44.7%, X 0.0% |
| l | 1 | 53.7% | 1 53.7%, l 29.8%, I 14.5% |
| m | M | 86.9% | M 86.9%, m 13.1%, n 0.0% |
| n | n | 95.8% | n 95.8%, M 2.9%, A 0.4% |
| o | 0 | 43.4% | 0 43.4%, Q 21.6%, O 17.9% |
| p | P | 55.9% | P 55.9%, p 18.6%, D 12.6% |
| q | 9 | 29.2% | 9 29.2%, g 26.1%, q 23.1% |
| r | r | 33.8% | r 33.8%, F 18.9%, Y 12.9% |
| s | S | 65.3% | S 65.3%, 5 28.3%, s 5.6% |
| t | t | 83.2% | t 83.2%, I 7.7%, 1 2.1% |
| u | U | 96.0% | U 96.0%, u 2.9%, W 0.8% |
| v | W | 25.2% | W 25.2%, V 25.2%, Y 9.4% |
| w | W | 86.5% | W 86.5%, M 7.1%, w 4.0% |
| x | X | 85.2% | X 85.2%, x 13.9%, K 0.3% |
| y | Y | 63.8% | Y 63.8%, y 13.1%, 5 6.0% |
| z | Z | 94.9% | Z 94.9%, z 4.9%, 2 0.1% |

## Categories and confusing pairs
Digits, uppercase and lowercase all ran through the actual model, including 0/O, 1/l, 2/Z, 5/S, 6/G, 8/B, C/c, P/p and X/x. Every sample and error is shown above and in `ml/reports/phase4_browser_samples.json`. No category accuracy is claimed for webcam writing. Observed synthetic errors include 1→I, 6→8, O→0, c→G, p→P and x→X.

## Webcam testing results
No physical camera or human writer is available to this sandbox. Actual finger-written 0–9, A–Z and a–z and requested confusing-pair evaluation remain unverified. No webcam predictions or webcam accuracy have been invented. Automated component tests simulate hand landmarks and stub the inference boundary solely to check multi-stroke timing, Clear cancellation and stale-result suppression; those test-only stubs are not part of the app. The live browser separately exercises the real downloaded CNN with actual WASM inference. Desktop 1280×1800, user viewport 635×495 and mobile 390×844 render correctly. Nine tests pass; app build checks pass.

## Domain mismatch and limitations
EMNIST is conventional pen-on-paper handwriting; the canvas uses uniform 8-pixel smoothed strokes. Scaling, motion smoothing and multiple strokes can alter proportions and local thickness; physical-camera effects have not yet been measured. Font-rendered samples visibly differ from handwritten shapes and show case/digit ambiguity even with correctly cropped and centered input. Existing Phase 3 findings include inherently similar upper/lowercase classes and class imbalance. Its 86.5% EMNIST test accuracy does not establish air-writing accuracy. No retraining or Phase 5 work was performed.

## Files modified or added
- `src/components/AirWriter.tsx` — completion lifecycle and output; webcam preserved.
- `src/lib/character-image.ts` — preprocessing and 62-class softmax decode.
- `src/lib/character-recognition.ts` — cached browser inference and weight integrity.
- `src/assets/character-cnn.asset.json` — converted model asset pointer.
- `src/components/AirWriter.test.tsx`, `src/lib/character-image.test.ts` — focused tests.
- `src/styles.css` — drawing color tokens.
- `ml/export_browser.py`, `ml/models/character_cnn/browser_export_report.json` — reproducible export and numerical parity.
- `ml/reports/phase4_browser_samples.json`, `ml/reports/phase4_completion_report.md` — honest results and report.
- `package.json`, `bun.lock` — ONNX Runtime Web dependency.
- `AGENTS.md`, `roadmap.md` — integration conventions and pending physical testing.

## Remaining validation
A person must use Start Camera, draw each character with pinches, wait for recognition, and record the expected character, prediction, confidence and top-three alternatives, clearing between samples. Repeat confusing pairs with several writers, distances and lighting conditions. This is pending Phase 4 evaluation, not Phase 5.
