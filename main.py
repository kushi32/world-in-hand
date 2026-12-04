"""World in Hand: hold and spin the Earth with hand gestures.

Run:  python main.py      Keys:  R = reset, F = fullscreen, Q / Esc = quit
"""
import time

import cv2

import controls as c
from earth import draw_globe, load_night, load_texture
from tracking import draw_hand, find_hands, make_tracker


def label(frame, msg, pos, scale=0.6, colour=(255, 255, 255), thick=2):
    """Text with a black outline, so it's readable on any background."""
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick)


def main():
    tracker = make_tracker()
    tex = load_texture()
    night = load_night()

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("World in Hand", cv2.WINDOW_NORMAL)
    start = time.time()
    last_ms = -1

    pinching = {"Left": False, "Right": False}
    globe = c.new_globe()
    angle = 0.0          # how far the globe has spun
    spin = 0.0           # spin speed (radians per frame)
    prev_sx = None       # last x of the swiping fingers
    fullscreen = False

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Can't read the webcam")
            break

        frame = cv2.flip(frame, 1)               # mirror like a selfie
        h, w = frame.shape[:2]

        # timestamps must always go up
        ms = max(int((time.time() - start) * 1000), last_ms + 1)
        last_ms = ms

        # ---- 1. hands and pinches ----
        hands = find_hands(tracker, frame, ms)
        for name in pinching:
            if name in hands:
                pinching[name] = c.update_pinch(pinching[name], hands[name])
            else:
                pinching[name] = False           # hand left the screen

        left = c.pinch_point(hands["Left"]) if pinching["Left"] else None
        right = c.pinch_point(hands["Right"]) if pinching["Right"] else None

        # ---- 2. create / move / resize ----
        # "together" distance grows with your hands, so it works near or far
        sizes = [c.hand_size(pts) for pts in hands.values()]
        create_gap = 1.2 * sum(sizes) / len(sizes) if sizes else c.CREATE_GAP

        was_on = globe["on"]
        c.update_globe(globe, left, right, create_gap)
        if globe["on"] and not was_on:
            spin = 0.02                          # a gentle spin when it's created

        # ---- 3. spin: pinch one hand, swipe the other ----
        mode = "free"
        spin_hand = None
        if globe["on"]:
            if left and right:
                mode = "catch"
            else:
                for holder, swiper in (("Left", "Right"), ("Right", "Left")):
                    if (pinching[holder] and swiper in hands and not pinching[swiper]
                            and (c.is_spin_pose(hands[swiper]) or not c.SPIN_NEEDS_PEACE)):
                        mode = "swipe"
                        spin_hand = swiper

        dx = 0
        if mode == "swipe":
            pts = hands[spin_hand]
            sx = (pts[8][0] + pts[12][0]) / 2    # between the two raised fingertips
            if prev_sx is not None:
                dx = (sx - prev_sx) * 640 / w    # same feel at any camera size
            prev_sx = sx
        else:
            prev_sx = None

        spin = c.update_spin(spin, mode, dx)
        angle += spin

        # ---- 4. draw: globe first, hands on top ----
        if globe["on"]:
            draw_globe(frame, tex, globe["x"], globe["y"], globe["r"], angle, night)

        for name, pts in hands.items():
            draw_hand(frame, pts)
            mid = c.pinch_point(pts)
            r = int(c.hand_size(pts) * 0.25)
            if pinching[name]:
                cv2.circle(frame, mid, r, (0, 255, 120), 2)    # green ring
                cv2.circle(frame, mid, 5, (0, 255, 120), -1)
            else:
                cv2.circle(frame, mid, r, (200, 200, 200), 1)  # thin grey ring

        if left and right:
            cv2.line(frame, left, right, (0, 255, 120), 2)

        if spin_hand:
            pts = hands[spin_hand]
            for tip in (8, 12):
                cv2.circle(frame, pts[tip], 8, (0, 165, 255), -1)
            label(frame, "SPIN", (pts[12][0] - 20, pts[12][1] - 25), 0.7, (0, 165, 255))

        # spin speed bar (bottom right)
        bar = int(abs(spin) / c.MAX_SPIN * 150)
        cv2.rectangle(frame, (w - 170, h - 30), (w - 20, h - 15), (255, 255, 255), 1)
        cv2.rectangle(frame, (w - 170, h - 30), (w - 170 + bar, h - 15), (0, 165, 255), -1)

        # ---- 5. hint text ----
        if not globe["on"]:
            if globe["armed"]:
                label(frame, "Now pull apart!", (20, 40), 0.9, (0, 255, 120))
            else:
                label(frame, "Pinch both hands, bring them together", (20, 40), 0.8)
        else:
            label(frame, "Pinch one hand, swipe the other to spin", (20, 35), 0.6)
        label(frame, "R = reset   F = fullscreen   Q = quit", (20, h - 20), 0.5, thick=1)

        cv2.imshow("World in Hand", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):                # q or Esc to quit
            break
        if key == ord("r"):                      # reset (hide the globe)
            globe = c.new_globe()
            spin = 0.0
        if key == ord("f"):                      # toggle fullscreen
            fullscreen = not fullscreen
            cv2.setWindowProperty("World in Hand", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    main()
