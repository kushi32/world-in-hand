"""Webcam hands: find them with MediaPipe and draw their skeletons."""
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# lines that join the 21 hand points into a skeleton
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (9, 10), (10, 11), (11, 12),           # middle
    (13, 14), (14, 15), (15, 16),          # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
]


def make_tracker():
    """Download the hand model if needed and start the tracker."""
    if not os.path.exists(MODEL):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def find_hands(tracker, frame, ms):
    """Return a dict like {"Left": pts, "Right": pts} for the hands on screen.

    pts is a list of 21 (x, y) pixel points.
    Hands are named by where they are on screen (left side = "Left").
    """
    h, w = frame.shape[:2]

    # MediaPipe wants RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect_for_video(mp_image, ms)

    hands = []
    for hand in result.hand_landmarks:
        hands.append([(int(p.x * w), int(p.y * h)) for p in hand])

    hands.sort(key=lambda pts: pts[0][0])      # sort by wrist x
    if len(hands) == 2:
        return {"Left": hands[0], "Right": hands[1]}
    if len(hands) == 1:
        return {"Left" if hands[0][0][0] < w / 2 else "Right": hands[0]}
    return {}


def draw_hand(frame, pts):
    """White skeleton lines with cyan dots."""
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (255, 229, 0), -1)   # cyan (OpenCV uses BGR)
