# Silent Lip Reader (Single-Speaker Model)

A real-time silent speech recognition prototype built with **PyTorch (3D-CNN + BiGRU)**, **MediaPipe Face Landmarker**, **OpenCV**, and **FastAPI**, with a clean web UI for live browser inference.

## Demo

https://github.com/user-attachments/assets/c377f14d-b75a-4f64-ac33-ad88ee0ce11c


*Note: This model is 100% visual-only (`audio: false`, no microphone or audio processing in the pipeline). Words are softly whispered in the demo video solely so viewers can follow along.*

## Overview
- **Vocabulary (9 classes):** `close`, `hello`, `no`, `open`, `podaa`, `silence`, `start`, `stop`, `yes`
- **Dataset:** ~1,082 custom-recorded clips (single speaker, 30 frames per clip, grayscale `88×48` aligned mouth crops)
- **Architecture:** 3D-CNN spatial-temporal feature extractor → 2-layer Bidirectional GRU → Linear classifier
- **Robustness:** Trained with brightness/contrast jitter for lighting stability (90–99% confidence in dimly lit rooms)
- **Preprocessing:** MediaPipe lip landmark alignment (`LIPS_INDEXES`, horizontal rotation correction, `PAD = 15`), plus a lip-opening motion gate (`LIP_MOTION_THRESHOLD = 0.06`) to filter silence

## Generalization & Current Limitations (v1)
This is intentionally scoped as a **single-speaker v1 prototype**. Cross-speaker testing showed that the model relies heavily on the primary speaker's lip geometry and pacing, so accuracy drops on unseen faces.
- **Next step (v2):** Multi-speaker dataset expansion (e.g., GRID Corpus or additional speakers) to improve generalization before public deployment.

## How to Run Locally
1. **Install dependencies:**
   ```bash
   pip install torch opencv-python mediapipe numpy fastapi uvicorn pydantic

```

2. **Start the FastAPI backend:**
```bash
uvicorn main:app --reload --port 8000

```


3. **Start the frontend (in a second terminal):**
```bash
python -m http.server 5500 --bind 127.0.0.1

```


4. Open **`http://127.0.0.1:5500`**, allow webcam access, and press **SPACE** to record a 30-frame word.
