"""Gestures: pinch, two-hand stretch, peace-sign swipe and spin.

No camera or drawing here, just maths, so it can be tested on its own.
"""

# ---- pinch ----
PINCH_ON = 0.35     # fingers closer than this (x hand size) = pinch starts
PINCH_OFF = 0.50    # fingers further than this = pinch ends

# ---- globe ----
CREATE_GAP = 70     # default "ready to create" distance (main.py scales it to your hands)
MIN_R = 25          # smallest globe radius
SMOOTH = 0.4        # 0..1, higher = follows hands faster

# ---- spin ----
SPIN_NEEDS_PEACE = False   # True = the swiping hand must make a peace sign
SPIN_GAIN = 0.004   # how much a swipe speeds up the spin
MAX_SPIN = 0.3      # fastest spin (radians per frame)
FRICTION = 0.985    # 0..1, closer to 1 = keeps spinning longer
CATCH = 0.8         # how quickly a two-hand pinch stops it


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def hand_size(pts):
    """Wrist to middle knuckle, in pixels."""
    return dist(pts[0], pts[9])


def pinch_point(pts):
    """Halfway between thumb tip (4) and index tip (8)."""
    return ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)


def update_pinch(was_pinching, pts):
    """Two thresholds (hysteresis) so the pinch doesn't flicker."""
    gap = dist(pts[4], pts[8]) / max(hand_size(pts), 1)
    if was_pinching and gap > PINCH_OFF:
        return False
    if not was_pinching and gap < PINCH_ON:
        return True
    return was_pinching


def new_globe():
    return {"on": False, "armed": False, "x": 0.0, "y": 0.0, "r": 0.0}


def update_globe(globe, left, right, create_gap=CREATE_GAP):
    """left / right = that hand's pinch point (x, y), or None if not pinching.

    create_gap = how close the pinches must get to be "ready to create".
    """
    if left is None or right is None:
        globe["armed"] = False                   # needs both hands pinching
        return

    gap = dist(left, right)
    mid = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)

    if not globe["on"]:
        # create: pinch both hands close together, then pull apart
        if gap < create_gap:
            globe["armed"] = True
        elif globe["armed"] and gap > create_gap * 1.5:
            globe["on"] = True
            globe["x"], globe["y"] = mid
            globe["r"] = gap / 2
        return

    # move + resize: the globe sits between your pinches
    target_r = max(gap / 2, MIN_R)
    globe["x"] += (mid[0] - globe["x"]) * SMOOTH
    globe["y"] += (mid[1] - globe["y"]) * SMOOTH
    globe["r"] += (target_r - globe["r"]) * SMOOTH


def finger_up(pts, tip, joint):
    """A finger is up if its tip is further from the wrist than its middle joint."""
    return dist(pts[0], pts[tip]) > dist(pts[0], pts[joint]) * 1.1


def is_spin_pose(pts):
    """Index + middle up, ring + pinky down (like a peace sign)."""
    return (finger_up(pts, 8, 6) and finger_up(pts, 12, 10)
            and not finger_up(pts, 16, 14) and not finger_up(pts, 20, 18))


def update_spin(spin, mode, dx):
    """mode: "swipe" (setting speed), "catch" (both pinched) or "free"."""
    if mode == "swipe":
        if abs(dx) > 2:                          # ignore tiny shakes
            spin = spin * 0.6 + (-dx * SPIN_GAIN) * 0.4
        return max(-MAX_SPIN, min(MAX_SPIN, spin))   # holding the pose keeps it going
    if mode == "catch":
        return spin * CATCH                      # grabbed: stop quickly
    return spin * FRICTION                       # let go: slow down gently
