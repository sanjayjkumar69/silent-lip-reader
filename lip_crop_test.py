import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load the new MediaPipe Face Landmarker model we just downloaded
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# Outer lip dot numbers
LIPS_INDEXES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415
]

cap = cv2.VideoCapture(0)
start_time = time.time()
print("Press 'q' on the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip like a mirror
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert BGR (OpenCV) to RGB (MediaPipe)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # New Tasks API needs a timestamp in milliseconds for video
    timestamp_ms = int((time.time() - start_time) * 1000)
    results = detector.detect_for_video(mp_image, timestamp_ms)

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]

        xs = [int(landmarks[i].x * w) for i in LIPS_INDEXES]
        ys = [int(landmarks[i].y * h) for i in LIPS_INDEXES]

        # Add padding around the lips
        pad = 15
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(w, max(xs) + pad)
        y2 = min(h, max(ys) + pad)

        # Draw green box around lips
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Crop, convert to grayscale, resize for AI
        mouth_crop = frame[y1:y2, x1:x2]
        if mouth_crop.size > 0:
            mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY)
            mouth_resized = cv2.resize(mouth_gray, (88, 48))

            # Show zoomed-in preview
            mouth_preview = cv2.resize(mouth_resized, (220, 120))
            cv2.imshow("AI Input (Cropped Mouth)", mouth_preview)

    cv2.imshow("Lip Tracking Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()