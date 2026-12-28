# Air Script AI ✍️

### Real-Time Air Handwriting Recognition Using Computer Vision and Deep Learning

Air Script AI is a browser-based handwriting recognition system that allows users to write individual letters and digits in the air using their index finger. A webcam tracks hand movements, detects thumb–index finger pinching, captures the writing trajectory and uses a Convolutional Neural Network (CNN) to recognize the completed character.

The trained model runs directly in the browser using ONNX Runtime Web. Camera images and drawings are not uploaded to a prediction server.

---

## 🚀 Key Features

- **Real-Time Hand Tracking:** Uses MediaPipe HandLandmarker to detect and track hand landmarks through a webcam.
- **Air Writing:** Uses thumb–index finger pinching to start and stop drawing.
- **Smooth Drawing:** Captures fingertip movements and supports multiple strokes.
- **Character Recognition:** Recognizes 62 classes, including digits, uppercase letters and lowercase letters.
- **AI-Powered Predictions:** Uses a PyTorch-trained CNN exported to ONNX.
- **Browser-Based Inference:** Runs character predictions locally through ONNX Runtime Web.
- **Prediction Confidence:** Displays the predicted character, probability and top-three alternatives.
- **Smart Preprocessing:** Crops, resizes and centers drawings into a 28 × 28 image.
- **Configurable Recognition Delay:** Supports a completion pause between 0.3 and 3 seconds.
- **Camera Management:** Supports Start, Stop, Restart and Clear Canvas operations.

---

## 🧠 How It Works

The application follows this processing pipeline:

```text
          Webcam Input
                |
                v
       MediaPipe Hand Tracking
                |
                v
       Detect Hand Landmarks
                |
                v
       Thumb–Index Finger Pinch
                |
                v
       Capture Fingertip Movement
                |
                v
          Drawing Canvas
                |
                v
       Character Completion
                |
                v
       Image Preprocessing
                |
                v
         28 × 28 Image
                |
                v
        CharacterCNN Model
                |
                v
         ONNX Runtime Web
                |
                v
          62 Output Logits
                |
                v
          Softmax Decoding
                |
                v
       Character Prediction
```

### Recognition Process

1. The webcam captures the user's hand.
2. MediaPipe identifies 21 hand landmarks.
3. The system detects the distance between the thumb tip and index fingertip to identify a pinch.
4. When pinching, index fingertip movements are captured as drawing strokes.
5. Releasing the pinch ends the current stroke.
6. After the completion pause, the drawing is preprocessed.
7. The processed image is converted into a 28 × 28 grayscale representation.
8. The CNN predicts one of the 62 character classes.
9. Softmax converts the model logits into probability values.
10. The application displays the predicted character and its top-three alternatives.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React 19, TypeScript, TSX |
| Application Framework | TanStack Start, TanStack Router |
| Build Tool | Vite |
| UI and Styling | Tailwind CSS, Radix UI |
| Hand Tracking | MediaPipe Tasks Vision |
| Machine Learning | Python, PyTorch |
| Data Processing | NumPy, Pillow |
| Model Architecture | Convolutional Neural Network (CNN) |
| Model Format | ONNX |
| Browser Inference | ONNX Runtime Web |
| Testing | Vitest, Python unittest |

---

## 🤖 Machine Learning Model

Air Script AI uses a custom-trained Convolutional Neural Network called **CharacterCNN**.

### Model Architecture

```text
Input Image: 1 × 28 × 28
          |
          v
Conv2D (1 → 32)
          |
Batch Normalization
          |
ReLU Activation
          |
Max Pooling
          |
Dropout (0.25)
          |
          v
Conv2D (32 → 64)
          |
Batch Normalization
          |
ReLU Activation
          |
Max Pooling
          |
Dropout (0.25)
          |
          v
Flatten (3136)
          |
          v
Fully Connected (3136 → 256)
          |
Batch Normalization
          |
ReLU Activation
          |
Dropout (0.5)
          |
          v
Fully Connected (256 → 62)
          |
          v
       62 Logits
```

**Total trainable parameters:** 838,174

### Model Training Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Loss function: Cross Entropy
- Batch size: 512
- Maximum epochs: 24
- Training approach: Random 217,000-sample subset per epoch
- Training framework: PyTorch

### Dataset

The model uses the official NIST EMNIST ByClass dataset.

| Dataset information | Value |
|---|---:|
| Total samples | 814,255 |
| Character classes | 62 |
| Image dimensions | 28 × 28 |
| Channels | 1 (Grayscale) |
| Training samples | 651,377 |
| Validation samples | 81,422 |
| Test samples | 81,456 |

Character categories:

- Digits: 0–9
- Uppercase letters: A–Z
- Lowercase letters: a–z

The original official EMNIST training and test datasets were pooled and subsequently split into training, validation and test sets using stratification, exact-duplicate grouping and random seed 42.

**Important:** The resulting test set is not the original official EMNIST test benchmark split.

---

## 📊 Model Evaluation

The following results are from the saved Phase 3 model evaluation.

| Metric | Result |
|---|---:|
| Test accuracy (Top-1) | 86.4749% |
| Top-3 accuracy | 99.0658% |
| Macro F1-score | 71.9002% |
| Test samples | 81,456 |

### ONNX Export Verification

- 64 out of 64 test cases produced matching top predictions between PyTorch and ONNX.
- Maximum absolute logit difference: 0.000009537.

### Inference Performance

Measured in the project's sandbox environment:

| Metric | Result |
|---|---:|
| Median inference time | 1.4 ms |
| P95 inference time | 4.2 ms |
| Median preprocessing time | 6.05 ms |
| P95 preprocessing time | 17.5 ms |

These are environment-specific measurements, not guaranteed performance on every device.

**Real-world accuracy limitation:** No real finger-written webcam samples have been collected yet. Therefore, the 86.4749% result represents performance on the project's EMNIST test split, not real-world air-writing accuracy.

---

## 💻 Installation and Setup

### Prerequisites

Install the following:

- Node.js 22 or later
- Python 3.11 or later
- Git
- A webcam
- A modern browser supporting webcam access

### 1. Clone the Repository

```bash
git clone https://github.com/vishwanathreddy3345/Air-Script-AI.git

cd Air-Script-AI
```

### 2. Install Frontend Dependencies

```bash
npm install
```

### 3. Prepare the ONNX Model

If the repository includes the trained ONNX model under `models/`, copy it into the public directory:

```powershell
Copy-Item models/character_cnn.onnx public/character_cnn.onnx
```

Configure the model URL:

```powershell
$env:VITE_CHARACTER_MODEL_URL="/character_cnn.onnx"
```

### 4. Start the Application

```bash
npm run dev -- --host 127.0.0.1 --port 8080
```

Open:

```text
http://localhost:8080
```

Allow webcam permission when requested.

Camera access requires localhost or HTTPS.

**Model hosting note:** The default model configuration can use a hosted Lovable asset URL. The local model URL configuration above allows the browser to load the model from the application's public directory instead. The current build also uses `@lovable.dev/vite-tanstack-config`, so this is not a completely Lovable-independent build.

---

## 🧪 Machine Learning Setup

To prepare the Python environment:

```powershell
py -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r ml/requirements.txt
```

### Train the Model

```bash
python ml/prepare_dataset.py

python ml/train.py

python ml/evaluate.py
```

### Export the Model to ONNX

```bash
python ml/export_browser.py --output public/character_cnn.onnx
```

### Run Offline Prediction

```bash
python ml/predict.py path\to\character.png
```

The Python prediction script is an offline utility. Browser-based application recognition uses ONNX Runtime Web.

**Note:** Dataset preparation requires downloading more than 560 MB of source data and sufficient memory and disk space for processed arrays. Training and evaluation can overwrite model and report artifacts.

---

## 🎮 How to Use

1. Open the application in your browser.
2. Click **Start Camera**.
3. Show one hand to the webcam.
4. Bring your thumb and index finger together to activate drawing.
5. Move your index fingertip to write a character in the air.
6. Release the pinch to finish a stroke.
7. Complete the character and wait for the recognition pause.
8. View the predicted character, confidence and alternative predictions.
9. Click **Clear Canvas** before writing another character.

**Currently supported:** Individual character recognition, not automatic word or sentence recognition.

---

## 🧪 Testing

Run the JavaScript test suite:

```bash
npm test
```

Run Python tests:

```bash
python -m unittest discover -s ml -p "test_*.py" -v
```

Build the application:

```bash
npm run build
```

Preview the production build:

```bash
npm run preview
```

The documented final automated test results were:

- 27 JavaScript tests passed.
- 7 Python tests passed.

Camera and landmark unit tests use mocks and do not constitute physical webcam hardware validation.

---

## 📁 Project Structure

```text
Air-Script-AI/
│
├── src/
│   ├── components/
│   │   └── AirWriter.tsx
│   ├── lib/
│   │   ├── hand-geometry.ts
│   │   ├── character-image.ts
│   │   └── character-recognition.ts
│   ├── routes/
│   ├── assets/
│   └── test/
│
├── ml/
│   ├── prepare_dataset.py
│   ├── character_image.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── export_browser.py
│   ├── requirements.txt
│   ├── models/
│   ├── data/
│   └── reports/
│
├── models/
│   └── character_cnn.onnx
│
├── public/
│
├── package.json
├── package-lock.json
├── README.md
└── .gitignore
```

---

## ⚠️ Current Limitations and Future Improvements

Air Script AI is a working character-recognition prototype, but several areas require further development.

### Current Limitations

- Recognition is limited to isolated letters and digits.
- Similar-looking characters such as `0/O`, `1/l/I`, `2/Z` and `5/S` can be confused.
- The training dataset is based on EMNIST rather than real air-written characters.
- Real-user webcam accuracy has not yet been established.
- Recognition performance can vary with hand movement, lighting and camera conditions.
- Word-level and sentence-level recognition are not implemented.
- Confidence scores are model probabilities, not guarantees of correctness.

### Future Development

- Collect real air-writing samples from multiple users.
- Evaluate performance across different writing styles and camera conditions.
- Improve recognition of visually similar characters.
- Explore writer-independent model evaluation.
- Develop continuous word and sentence recognition.
- Investigate context-aware prediction.
- Improve deployment independence and model delivery.
- Evaluate performance on different devices and browsers.

---

## 🔐 Privacy

The application performs character recognition locally in the browser using ONNX Runtime Web.

Camera images and drawing data are not uploaded to a prediction server.

The application still requires access to external resources for some runtime dependencies and its default hosted model configuration unless these are served locally.

---

## 👨‍💻 Developer

**Vishwanath Reddy**

Information Science and Engineering | Software Development | AI/ML

GitHub: [@vishwanathreddy3345](https://github.com/vishwanathreddy3345)

Project Repository: [Air-Script-AI](https://github.com/vishwanathreddy3345/Air-Script-AI)

---

*Air Script AI — Turning hand movements into digital characters through computer vision and deep learning.*
