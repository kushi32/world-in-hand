import os
import time
import urllib.request

import cv2
import numpy as np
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

# ---- Earth texture (downloads once) ----
TEXTURE = os.path.join("assets", "earth.jpg")
TEXTURE_URL = "https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg"

if not os.path.exists(TEXTURE):
    print("Downloading Earth texture...")
    os.makedirs("assets", exist_ok=True)
    urllib.request.urlretrieve(TEXTURE_URL, TEXTURE)

earth = cv2.imread(TEXTURE)                    # BGR, same as the webcam
earth = cv2.resize(earth, (1024, 512))         # smaller = faster
TEX_H, TEX_W = earth.shape[:2]

# light comes from the upper left, slightly in front
LIGHT = np.array([-0.5, -0.5, 0.7])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def draw_globe(frame, cx, cy, r, angle):
    """Draw a spinning Earth of radius r centred at (cx, cy)."""
    r = int(r)
    if r < 2:
        return

    # a grid of points from -1 to 1 covering the globe's square
    ys, xs = np.mgrid[-r:r + 1, -r:r + 1] / r
    inside = xs ** 2 + ys ** 2 <= 1.0            # only the round part
    zs = np.sqrt(np.clip(1.0 - xs ** 2 - ys ** 2, 0, None))   # how far it bulges out

    # spin around the vertical axis
    c, s = np.cos(angle), np.sin(angle)
    x_rot = xs * c + zs * s
    z_rot = -xs * s + zs * c

    # point on the sphere -> longitude / latitude -> pixel in the texture
    lon = np.arctan2(x_rot, z_rot)               # -pi .. pi
    lat = np.arcsin(np.clip(-ys, -1, 1))         # -pi/2 .. pi/2
    u = ((lon / (2 * np.pi) + 0.5) * (TEX_W - 1)).astype(int)
    v = ((0.5 - lat / np.pi) * (TEX_H - 1)).astype(int)
    colour = earth[v, u].astype(np.float32)

    # shading: brighter where the surface faces the light
    light = xs * LIGHT[0] + ys * LIGHT[1] + zs * LIGHT[2]
    shade = 0.3 + 0.9 * np.clip(light, 0, 1)
    colour = np.clip(colour * shade[..., None], 0, 255).astype(np.uint8)

    # paste onto the frame (cut off any part outside the screen)
    h, w = frame.shape[:2]
    x0, y0 = int(cx) - r, int(cy) - r
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + 2 * r + 1, w), min(y0 + 2 * r + 1, h)
    if fx0 >= fx1 or fy0 >= fy1:
        return                                   # completely off screen

    gx0, gy0 = fx0 - x0, fy0 - y0
    gx1, gy1 = gx0 + (fx1 - fx0), gy0 + (fy1 - fy0)
    region = frame[fy0:fy1, fx0:fx1]
    mask = inside[gy0:gy1, gx0:gx1]
    region[mask] = colour[gy0:gy1, gx0:gx1][mask]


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


# ---- globe controls ----
CREATE_GAP = 70     # pinches closer than this (pixels) = ready to create
MIN_R = 25          # smallest globe radius
SMOOTH = 0.4        # 0..1, higher = follows hands faster

globe = {"on": False, "armed": False, "x": 0.0, "y": 0.0, "r": 0.0}


def update_globe(globe, left, right):
    """left / right = that hand's pinch point (x, y), or None if not pinching."""
    if left is None or right is None:
        globe["armed"] = False                   # needs both hands pinching
        return

    gap = dist(left, right)
    mid = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)

    if not globe["on"]:
        # create: pinch both hands close together, then pull apart
        if gap < CREATE_GAP:
            globe["armed"] = True
        elif globe["armed"] and gap > CREATE_GAP * 1.5:
            globe["on"] = True
            globe["x"], globe["y"] = mid
            globe["r"] = gap / 2
        return

    # move + resize: the globe sits between your pinches
    target_r = max(gap / 2, MIN_R)
    globe["x"] += (mid[0] - globe["x"]) * SMOOTH
    globe["y"] += (mid[1] - globe["y"]) * SMOOTH
    globe["r"] += (target_r - globe["r"]) * SMOOTH

# ---- webcam ----
cap = cv2.VideoCapture(0)
start = time.time()
last_ms = -1
angle = 0.0                                      # how far the globe has spun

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

    # ---- 1. work out each hand's pinch ----
    seen = []
    info = {}                                    # label -> (pts, size, pinch point)
    for pts, label in zip(hands, labels):
        seen.append(label)
        size = dist(pts[0], pts[9])              # wrist to middle knuckle
        gap = dist(pts[4], pts[8]) / max(size, 1)

        if pinching[label] and gap > PINCH_OFF:
            pinching[label] = False
        elif not pinching[label] and gap < PINCH_ON:
            pinching[label] = True

        mid = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
        info[label] = (pts, size, mid)

    # forget the pinch of any hand that left the screen
    for label in pinching:
        if label not in seen:
            pinching[label] = False

    # ---- 2. update the globe from the two pinches ----
    left = info["Left"][2] if pinching["Left"] and "Left" in info else None
    right = info["Right"][2] if pinching["Right"] and "Right" in info else None
    update_globe(globe, left, right)

    # ---- 3. draw the globe first, so hands appear on top ----
    angle += 0.02
    if globe["on"]:
        draw_globe(frame, globe["x"], globe["y"], globe["r"], angle)

    # ---- 4. draw hands, rings and labels ----
    for label, (pts, size, mid) in info.items():
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 229, 0), -1)   # cyan (OpenCV uses BGR)

        r = int(size * 0.35)
        if pinching[label]:
            cv2.circle(frame, mid, r, (0, 255, 120), 3)        # green ring
            cv2.circle(frame, mid, 6, (0, 255, 120), -1)
        else:
            cv2.circle(frame, mid, r, (180, 180, 180), 1)      # thin grey ring

        cv2.putText(frame, label + (" PINCH" if pinching[label] else ""),
                    (pts[12][0] - 30, pts[12][1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # line between the two pinches while both are held
    if left and right:
        cv2.line(frame, left, right, (0, 255, 120), 2)

    # ---- 5. hint text ----
    if not globe["on"]:
        hint = "Pull apart to create!" if globe["armed"] else "Pinch both hands together"
        cv2.putText(frame, hint, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2)
    cv2.putText(frame, "R = reset   Q = quit", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("World in Hand", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):           # q or Esc to quit
        break
    if key == ord("r"):                 # r = reset (hide the globe)
        globe.update(on=False, armed=False)

cap.release()
cv2.destroyAllWindows()
landmarker.close()