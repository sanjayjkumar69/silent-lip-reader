import cv2
import os
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Settings ---
FRAMES_PER_CLIP = 30      # Number of mouth frames saved per word
MOUTH_W, MOUTH_H = 88, 48 # Size of each saved black-and-white mouth image
PAD = 15                  # Extra breathing room around lips

# Outer lip dot numbers
LIPS_INDEXES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415
]

# Ask which word you want to record right now
word = input("Enter the word to record (e.g., open, close, yes, no): ").strip().lower()
save_dir = os.path.join("dataset", word)
os.makedirs(save_dir, exist_ok=True)

# Count how many clips already exist so we don't overwrite them
existing_clips = [d for d in os.listdir(save_dir) if d.startswith("clip_")]
clip_num = len(existing_clips) + 1

# Load MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
start_time = time.time()

recording = False
buffer_frames = []

print(f"\nRecording word: '{word.upper()}'")
print("Press SPACE to record 1 clip. Press 'q' to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Copy the clean frame BEFORE drawing any green boxes or text
    clean_frame = frame.copy()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)
    results = detector.detect_for_video(mp_image, timestamp_ms)

    mouth_resized = None

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]
        xs = [int(landmarks[i].x * w) for i in LIPS_INDEXES]
        ys = [int(landmarks[i].y * h) for i in LIPS_INDEXES]

        x1 = max(0, min(xs) - PAD)
        y1 = max(0, min(ys) - PAD)
        x2 = min(w, max(xs) + PAD)
        y2 = min(h, max(ys) + PAD)

        # Crop from clean_frame (NO green border inside!)
        mouth_crop = clean_frame[y1:y2, x1:x2]
        if mouth_crop.size > 0:
            mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY)
            mouth_resized = cv2.resize(mouth_gray, (MOUTH_W, MOUTH_H))

        # Draw green box (red while recording) on the display frame
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Save frames while recording
    if recording and mouth_resized is not None:
        buffer_frames.append(mouth_resized)
        cv2.putText(frame, f"RECORDING... {len(buffer_frames)}/{FRAMES_PER_CLIP}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        if len(buffer_frames) == FRAMES_PER_CLIP:
            clip_folder = os.path.join(save_dir, f"clip_{clip_num:03d}")
            os.makedirs(clip_folder, exist_ok=True)
            for idx, img in enumerate(buffer_frames):
                cv2.imwrite(os.path.join(clip_folder, f"{idx:02d}.png"), img)
            print(f"Saved {clip_folder} ({FRAMES_PER_CLIP} frames)")
            clip_num += 1
            buffer_frames = []
            recording = False
    else:
        cv2.putText(frame, f"Word: {word.upper()} | Saved: {clip_num - 1} | SPACE=Record, Q=Quit",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Data Recorder", frame)
    key = cv2.waitKey(10) & 0xFF

    if (key == ord(' ') or key == ord('r')) and not recording:
        print(">> Started recording!")
        buffer_frames = []
        recording = True
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nDone! Total clips saved for '{word}': {clip_num - 1}")