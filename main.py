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

# ---- pinch settings ----
PINCH_ON = 0.35    # fingers closer than this (x hand size) = pinch starts
PINCH_OFF = 0.50   # fingers further than this = pinch ends
pinching = {"Left": False, "Right": False}   # remembers each hand's pinch


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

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

    # turn each hand into screen points
    hands = []
    for hand in result.hand_landmarks:
        hands.append([(int(p.x * w), int(p.y * h)) for p in hand])

    # name hands by where they are on screen (left side = "Left")
    hands.sort(key=lambda pts: pts[0][0])      # sort by wrist x
    if len(hands) == 2:
        labels = ["Left", "Right"]
    elif len(hands) == 1:
        labels = ["Left" if hands[0][0][0] < w / 2 else "Right"]
    else:
        labels = []

    seen = []
    for pts, label in zip(hands, labels):
        seen.append(label)

        # draw the skeleton
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 229, 0), -1)   # cyan (OpenCV uses BGR)

        # ---- pinch: thumb tip (4) to index tip (8) ----
        size = dist(pts[0], pts[9])            # wrist to middle knuckle
        gap = dist(pts[4], pts[8]) / max(size, 1)

        if pinching[label] and gap > PINCH_OFF:
            pinching[label] = False
        elif not pinching[label] and gap < PINCH_ON:
            pinching[label] = True

        # ring between thumb and index tips
        mid = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
        r = int(size * 0.35)
        if pinching[label]:
            cv2.circle(frame, mid, r, (0, 255, 120), 3)        # green ring
            cv2.circle(frame, mid, 6, (0, 255, 120), -1)       # dot in the middle
        else:
            cv2.circle(frame, mid, r, (180, 180, 180), 1)      # thin grey ring

        cv2.putText(frame, label + (" PINCH" if pinching[label] else ""),
                    (pts[12][0] - 30, pts[12][1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # forget the pinch of any hand that left the screen
    for label in pinching:
        if label not in seen:
            pinching[label] = False

    cv2.imshow("World in Hand", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):           # q or Esc to quit
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()