import threading
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Exact same settings as record_data.py ---
FRAMES_PER_CLIP = 30
MOUTH_W, MOUTH_H = 88, 48
PAD = 15
# Minimum lip-opening change (normalized) during the 30 frames to count as speech
LIP_MOTION_THRESHOLD = 0.06

LIPS_INDEXES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415
]

# 1. Exact same model architecture as train.py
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

# Helper: Rotate frame so mouth is strictly horizontal before cropping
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
        return None, angle
    mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY)
    mouth_resized = cv2.resize(mouth_gray, (MOUTH_W, MOUTH_H))
    return mouth_resized, angle

# UI Helper: Clean top HUD (no dark bars, crisp text)
def draw_hud(frame, state, last_pred, last_conf, rec_count):
    h, w = frame.shape[:2]

    # Clean, sharp shadow (same thickness so small text never smears)
    def put_text_clean(img, text, pos, font, scale, color, thickness):
        x, y = pos
        cv2.putText(img, text, (x + 1, y + 1), font, scale, (10, 10, 10), thickness, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    # --- Top Accent / Progress Bar ---
    conf_norm = max(0.0, min(1.0, last_conf / 100.0))
    if state == "recording":
        accent = (70, 70, 255)      # Crisp red
        status_label = f"RECORDING  {rec_count}/{FRAMES_PER_CLIP}"
        main_text = "SPEAK NOW..."
        right_text = f"{int((rec_count / FRAMES_PER_CLIP) * 100)}%"
        fill_ratio = rec_count / FRAMES_PER_CLIP
    elif state == "thinking":
        accent = (50, 180, 255)     # Warm amber
        status_label = "ANALYZING"
        main_text = "THINKING..."
        right_text = ""
        fill_ratio = 1.0
    else:
        if last_pred == "SILENCE":
            accent = (180, 185, 195)
        elif last_conf >= 80:
            accent = (100, 225, 125)
        elif last_conf > 0:
            accent = (50, 185, 255)
        else:
            accent = (160, 165, 178)
        status_label = "READY  |  PREDICTION"
        main_text = last_pred
        right_text = f"{last_conf:.1f}%" if last_conf > 0 else ""
        fill_ratio = conf_norm

    # Slim bar right along the top edge
    bar_x, bar_y, bar_w, bar_h = 24, 16, w - 48, 6
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (65, 68, 76), -1)
    fill_w = int(bar_w * fill_ratio)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), accent, -1)

    # Status dot + label
    cv2.circle(frame, (30, 42), 5, accent, -1, cv2.LINE_AA)
    put_text_clean(frame, status_label, (44, 47),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 238, 245), 1)

    # Main predicted word (top-left)
    put_text_clean(frame, main_text, (24, 82),
                   cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 2)

    # Confidence percentage (top-right)
    if right_text:
        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_DUPLEX, 0.85, 1)
        put_text_clean(frame, right_text, (w - rw - 24, 82),
                       cv2.FONT_HERSHEY_DUPLEX, 0.85, accent, 1)

    # --- Subtle controls hint (bottom-right) ---
    hint = "SPACE: Record   |   Q: Quit"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    put_text_clean(frame, hint, (w - hw - 20, h - 18),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 228, 235), 1)

    return frame

# 2. Load trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("lip_model.pth", map_location=device)
classes = checkpoint["classes"]

model = LipReaderNet(len(classes)).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()
print("Loaded classes:", classes)

# 3. Setup MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

state = "idle"
frames_buffer = []
lip_ratios_buffer = []
last_pred = "Press SPACE to speak"
last_conf = 0.0
is_predicting = False

def run_prediction(clip, lip_ratios):
    global last_pred, last_conf, is_predicting, state

    lip_change = max(lip_ratios) - min(lip_ratios)
    if lip_change < LIP_MOTION_THRESHOLD:
        last_pred = "SILENCE"
        last_conf = 100.0
        print(f"Predicted: SILENCE (lip_change: {lip_change:.4f})")
        is_predicting = False
        state = "idle"
        return

    tensor = torch.tensor(clip).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        top3 = torch.topk(probs, 3)
        top_idx = top3.indices[0].item()
        last_pred = classes[top_idx].upper()
        last_conf = top3.values[0].item() * 100

    print(f"Predicted: {last_pred} ({last_conf:.1f}%) | lip_change: {lip_change:.4f}")
    print("Top 3:", [(classes[i], f"{p*100:.1f}%") for p, i in zip(top3.values, top3.indices)])
    is_predicting = False
    state = "idle"

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    clean_frame = frame.copy()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)
    results = detector.detect_for_video(mp_image, timestamp_ms)

    mouth_resized = None
    lip_ratio = 0.0
    if results.face_landmarks:
        landmarks = results.face_landmarks[0]
        xs = [int(landmarks[i].x * w) for i in LIPS_INDEXES]
        ys = [int(landmarks[i].y * h) for i in LIPS_INDEXES]

        mouth_height = abs(landmarks[14].y - landmarks[13].y)
        mouth_width = abs(landmarks[291].x - landmarks[61].x) + 1e-6
        lip_ratio = mouth_height / mouth_width

        mouth_resized, angle = extract_aligned_mouth(clean_frame, landmarks, w, h)

        x1 = max(0, min(xs) - PAD)
        y1 = max(0, min(ys) - PAD)
        x2 = min(w, max(xs) + PAD)
        y2 = min(h, max(ys) + PAD)
        color = (70, 70, 255) if state == "recording" else ((50, 180, 255) if state == "thinking" else (110, 225, 130))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    if state == "recording" and mouth_resized is not None:
        frames_buffer.append(mouth_resized.astype(np.float32) / 255.0)
        lip_ratios_buffer.append(lip_ratio)

        if len(frames_buffer) == FRAMES_PER_CLIP:
            clip = np.array(frames_buffer)
            ratios = list(lip_ratios_buffer)
            frames_buffer = []
            lip_ratios_buffer = []
            state = "thinking"
            is_predicting = True
            threading.Thread(target=run_prediction, args=(clip, ratios), daemon=True).start()

    frame = draw_hud(frame, state, last_pred, last_conf, len(frames_buffer))
    cv2.imshow("Silent Lip Reader - Live Demo", frame)

    key = cv2.waitKey(10) & 0xFF
    if (key == ord(' ') or key == ord('r')) and state == "idle" and not is_predicting:
        frames_buffer = []
        lip_ratios_buffer = []
        state = "recording"
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()