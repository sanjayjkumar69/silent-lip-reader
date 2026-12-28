import base64
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# --- Exact same settings as predict_live.py / record_data.py ---
FRAMES_PER_CLIP = 30
MOUTH_W, MOUTH_H = 88, 48
PAD = 15
LIP_MOTION_THRESHOLD = 0.06

LIPS_INDEXES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415
]

# Resolve paths (works whether run from root or backend/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "lip_model.pth")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "..", "lip_model.pth")

TASK_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
if not os.path.exists(TASK_PATH):
    TASK_PATH = os.path.join(BASE_DIR, "..", "face_landmarker.task")

# 1. Exact same model architecture as train.py / predict_live.py
class LipReaderNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((30, 1, 1))
        )
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.squeeze(-1).squeeze(-1)
        x = x.permute(0, 2, 1)
        out, _ = self.gru(x)
        out = out.mean(dim=1)
        return self.fc(out)

# Exact same helper as predict_live.py
def extract_aligned_mouth(clean_frame, landmarks, w, h):
    left_corner = np.array([landmarks[61].x * w, landmarks[61].y * h], dtype=np.float32)
    right_corner = np.array([landmarks[291].x * w, landmarks[291].y * h], dtype=np.float32)

    dx = right_corner[0] - left_corner[0]
    dy = right_corner[1] - left_corner[1]
    angle = np.degrees(np.arctan2(dy, dx))

    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in LIPS_INDEXES], dtype=np.float32)
    center = (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))

    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned_frame = cv2.warpAffine(clean_frame, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    ones = np.ones((len(pts), 1), dtype=np.float32)
    pts_h = np.hstack([pts, ones])
    aligned_pts = (rot_mat @ pts_h.T).T

    x1 = max(0, int(np.min(aligned_pts[:, 0])) - PAD)
    y1 = max(0, int(np.min(aligned_pts[:, 1])) - PAD)
    x2 = min(w, int(np.max(aligned_pts[:, 0])) + PAD)
    y2 = min(h, int(np.max(aligned_pts[:, 1])) + PAD)

    mouth_crop = aligned_frame[y1:y2, x1:x2]
    if mouth_crop.size == 0:
        return None
    mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY)
    mouth_resized = cv2.resize(mouth_gray, (MOUTH_W, MOUTH_H))
    return mouth_resized

def decode_base64_frame(data_url: str):
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

# Load model once at startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)
classes = checkpoint["classes"]
model = LipReaderNet(len(classes)).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()
print(f"Loaded model ({len(classes)} classes) on {device}: {classes}")

# Setup MediaPipe Face Landmarker in IMAGE mode for stateless API requests
base_options = python.BaseOptions(model_asset_path=TASK_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

app = FastAPI(title="Silent Lip Reader API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    frames: List[str]

@app.get("/")
def health():
    return {"status": "ok", "classes": classes}

@app.post("/predict")
def predict(req: PredictRequest):
    mouth_frames = []
    lip_ratios = []

    for data_url in req.frames:
        frame = decode_base64_frame(data_url)
        if frame is None:
            continue

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect(mp_image)

        if not results.face_landmarks:
            continue

        landmarks = results.face_landmarks[0]
        mouth_height = abs(landmarks[14].y - landmarks[13].y)
        mouth_width = abs(landmarks[291].x - landmarks[61].x) + 1e-6
        lip_ratio = mouth_height / mouth_width

        mouth_resized = extract_aligned_mouth(frame, landmarks, w, h)
        if mouth_resized is not None:
            mouth_frames.append(mouth_resized.astype(np.float32) / 255.0)
            lip_ratios.append(lip_ratio)

    if len(mouth_frames) < 10:
        return {
            "prediction": "NO FACE DETECTED",
            "confidence": 0.0,
            "lip_change": 0.0,
            "top3": []
        }

    # Ensure exactly 30 frames (pad with last frame if a few dropped)
    while len(mouth_frames) < FRAMES_PER_CLIP:
        mouth_frames.append(mouth_frames[-1])
        lip_ratios.append(lip_ratios[-1])
    mouth_frames = mouth_frames[:FRAMES_PER_CLIP]
    lip_ratios = lip_ratios[:FRAMES_PER_CLIP]

    # Exact same silence gate as predict_live.py
    lip_change = max(lip_ratios) - min(lip_ratios)
    if lip_change < LIP_MOTION_THRESHOLD:
        return {
            "prediction": "SILENCE",
            "confidence": 1.0,
            "lip_change": round(float(lip_change), 4),
            "top3": [{"word": "silence", "confidence": 1.0}]
        }

    clip = np.array(mouth_frames, dtype=np.float32)
    tensor = torch.tensor(clip).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        top3 = torch.topk(probs, 3)

    top3_list = [
        {"word": classes[i.item()], "confidence": float(p.item())}
        for p, i in zip(top3.values, top3.indices)
    ]

    return {
        "prediction": top3_list[0]["word"].upper(),
        "confidence": top3_list[0]["confidence"],
        "lip_change": round(float(lip_change), 4),
        "top3": top3_list
    }