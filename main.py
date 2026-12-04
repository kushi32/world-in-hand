"""World in Hand: hold and spin the Earth with hand gestures.

Run:  python main.py      Keys:  R = reset, F = fullscreen, Q / Esc = quit
"""
import time

import cv2

import controls as c
from earth import draw_globe, load_texture
from tracking import draw_hand, find_hands, make_tracker


def main():
    tracker = make_tracker()
    tex = load_texture()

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
        for label in pinching:
            if label in hands:
                pinching[label] = c.update_pinch(pinching[label], hands[label])
            else:
                pinching[label] = False          # hand left the screen

        left = c.pinch_point(hands["Left"]) if pinching["Left"] else None
        right = c.pinch_point(hands["Right"]) if pinching["Right"] else None

        # ---- 2. create / move / resize ----
        was_on = globe["on"]
        c.update_globe(globe, left, right)
        if globe["on"] and not was_on:
            spin = 0.02                          # a gentle spin when it's created

        # ---- 3. spin: pinch one hand, peace sign + swipe with the other ----
        mode = "free"
        spin_hand = None
        if globe["on"]:
            if left and right:
                mode = "catch"
            else:
                for holder, swiper in (("Left", "Right"), ("Right", "Left")):
                    if (pinching[holder] and swiper in hands and not pinching[swiper]
                            and c.is_spin_pose(hands[swiper])):
                        mode = "swipe"
                        spin_hand = swiper

        dx = 0
        if mode == "swipe":
            pts = hands[spin_hand]
            sx = (pts[8][0] + pts[12][0]) / 2    # between the two raised fingertips
            if prev_sx is not None:
                dx = sx - prev_sx
            prev_sx = sx
        else:
            prev_sx = None

        spin = c.update_spin(spin, mode, dx)
        angle += spin

        # ---- 4. draw: globe first, hands on top ----
        if globe["on"]:
            draw_globe(frame, tex, globe["x"], globe["y"], globe["r"], angle)

        for label, pts in hands.items():
            draw_hand(frame, pts)
            mid = c.pinch_point(pts)
            r = int(c.hand_size(pts) * 0.35)
            if pinching[label]:
                cv2.circle(frame, mid, r, (0, 255, 120), 3)    # green ring
                cv2.circle(frame, mid, 6, (0, 255, 120), -1)
            else:
                cv2.circle(frame, mid, r, (180, 180, 180), 1)  # thin grey ring
            cv2.putText(frame, label + (" PINCH" if pinching[label] else ""),
                        (pts[12][0] - 30, pts[12][1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if left and right:
            cv2.line(frame, left, right, (0, 255, 120), 2)

        if spin_hand:
            pts = hands[spin_hand]
            for tip in (8, 12):
                cv2.circle(frame, pts[tip], 10, (0, 165, 255), -1)
            cv2.putText(frame, "SPIN", (pts[12][0] - 20, pts[12][1] - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        # spin speed bar (bottom right)
        bar = int(abs(spin) / c.MAX_SPIN * 150)
        cv2.rectangle(frame, (w - 170, h - 30), (w - 20, h - 15), (255, 255, 255), 1)
        cv2.rectangle(frame, (w - 170, h - 30), (w - 170 + bar, h - 15), (0, 165, 255), -1)

        # ---- 5. hint text ----
        if not globe["on"]:
            hint = "Pull apart to create!" if globe["armed"] else "Pinch both hands together"
            cv2.putText(frame, hint, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Pinch one hand + peace sign on the other, swipe to spin",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "R = reset   F = fullscreen   Q = quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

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
