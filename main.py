import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---- hand model (downloads once, ~8 MB) ----
MODEL = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

if not os.path.exists(MODEL):
    print("Downloading hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL)

# lines that join the 21 hand points into a skeleton
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (9, 10), (10, 11), (11, 12),           # middle
    (13, 14), (14, 15), (15, 16),          # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
]

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ---- webcam ----
cap = cv2.VideoCapture(0)
start = time.time()
last_ms = -1

while True:
    ok, frame = cap.read()
    if not ok:
        print("Can't read the webcam")
        break

    frame = cv2.flip(frame, 1)          # mirror like a selfie
    h, w = frame.shape[:2]

    # MediaPipe wants RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # timestamps must always go up
    ms = max(int((time.time() - start) * 1000), last_ms + 1)
    last_ms = ms
    result = landmarker.detect_for_video(mp_image, ms)

    # draw each hand's skeleton
    for hand in result.hand_landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 229, 0), -1)   # cyan (OpenCV uses BGR)

    cv2.imshow("World in Hand", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):           # q or Esc to quit
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()