"""Tests for the gestures and the globe drawing. Run:  python -m unittest"""
import unittest

import numpy as np

import controls as c
from earth import draw_globe


def fake_hand(up=(), pinch=False):
    """21 points for a hand pointing up. `up` = fingers raised: "index", "middle", "ring", "pinky"."""
    pts = [(0, 0)] * 21
    pts[0] = (100, 300)                                    # wrist
    bases = {"index": (5, 80), "middle": (9, 100), "ring": (13, 120), "pinky": (17, 140)}
    for name, (first, x) in bases.items():
        pts[first] = (x, 230)                              # knuckle
        pts[first + 1] = (x, 200)                          # middle joint
        if name in up:
            pts[first + 2], pts[first + 3] = (x, 170), (x, 140)   # straight up
        else:
            pts[first + 2], pts[first + 3] = (x, 230), (x, 260)   # curled back down
    pts[1], pts[2], pts[3] = (70, 280), (55, 255), (45, 235)
    pts[4] = pts[8] if pinch else (30, 215)                # thumb tip on index tip = pinch
    return pts


class TestPinch(unittest.TestCase):
    def test_pinch_starts(self):
        self.assertTrue(c.update_pinch(False, fake_hand(up=["index"], pinch=True)))

    def test_open_hand_is_not_pinch(self):
        self.assertFalse(c.update_pinch(False, fake_hand(up=["index"])))

    def test_pinch_ends_when_fingers_open(self):
        self.assertFalse(c.update_pinch(True, fake_hand(up=["index"])))


class TestGlobe(unittest.TestCase):
    def test_create_needs_together_then_apart(self):
        g = c.new_globe()
        c.update_globe(g, (300, 200), (380, 200))           # apart without arming first
        self.assertFalse(g["on"])
        c.update_globe(g, (300, 200), (330, 200))           # together = armed
        self.assertTrue(g["armed"])
        c.update_globe(g, (250, 200), (380, 200))           # pull apart = created
        self.assertTrue(g["on"])
        self.assertAlmostEqual(g["r"], 65)

    def test_bigger_hands_arm_from_further_apart(self):
        g = c.new_globe()
        c.update_globe(g, (300, 200), (420, 200), create_gap=150)   # 120 apart, big hands
        self.assertTrue(g["armed"])

    def test_letting_go_disarms(self):
        g = c.new_globe()
        c.update_globe(g, (300, 200), (330, 200))
        c.update_globe(g, None, (330, 200))
        self.assertFalse(g["armed"])

    def test_move_and_resize(self):
        g = c.new_globe()
        c.update_globe(g, (300, 200), (330, 200))
        c.update_globe(g, (250, 200), (380, 200))
        for _ in range(50):
            c.update_globe(g, (100, 100), (300, 300))
        self.assertAlmostEqual(g["x"], 200, delta=1)
        self.assertAlmostEqual(g["y"], 200, delta=1)
        self.assertAlmostEqual(g["r"], 141.4, delta=1)

    def test_globe_never_too_small(self):
        g = {"on": True, "armed": False, "x": 0.0, "y": 0.0, "r": 100.0}
        for _ in range(50):
            c.update_globe(g, (200, 200), (201, 200))
        self.assertGreaterEqual(g["r"], c.MIN_R - 0.01)


class TestSpin(unittest.TestCase):
    def test_peace_sign(self):
        self.assertTrue(c.is_spin_pose(fake_hand(up=["index", "middle"])))

    def test_open_hand_is_not_peace_sign(self):
        self.assertFalse(c.is_spin_pose(fake_hand(up=["index", "middle", "ring", "pinky"])))

    def test_swipe_left_spins(self):
        spin = 0.0
        for _ in range(5):
            spin = c.update_spin(spin, "swipe", -20)
        self.assertGreater(spin, 0.05)

    def test_holding_keeps_speed(self):
        self.assertEqual(c.update_spin(0.1, "swipe", 0), 0.1)

    def test_spin_has_a_top_speed(self):
        self.assertLessEqual(abs(c.update_spin(5.0, "swipe", -500)), c.MAX_SPIN)

    def test_letting_go_slows_down(self):
        spin = 0.1
        for _ in range(60):
            spin = c.update_spin(spin, "free", 0)
        self.assertLess(spin, 0.05)

    def test_catch_stops_fast(self):
        spin = 0.1
        for _ in range(10):
            spin = c.update_spin(spin, "catch", 0)
        self.assertLess(spin, 0.02)


class TestDrawing(unittest.TestCase):
    def setUp(self):
        self.tex = np.full((64, 128, 3), 200, np.uint8)     # plain grey "Earth"

    def test_draws_in_the_middle(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        draw_globe(frame, self.tex, 320, 240, 100, 0.0)
        self.assertGreater(frame[240, 320].sum(), 0)        # centre is painted
        self.assertEqual(frame[10, 10].sum(), 0)            # corner is untouched

    def test_night_lights_show_on_dark_side(self):
        day_only = np.zeros((480, 640, 3), np.uint8)
        with_night = np.zeros((480, 640, 3), np.uint8)
        dark_tex = np.zeros((64, 128, 3), np.uint8)              # black "Earth"
        lights = np.full((200, 400, 3), 255, np.uint8)           # all city lights (different size on purpose)
        draw_globe(day_only, dark_tex, 320, 240, 100, 0.0)
        draw_globe(with_night, dark_tex, 320, 240, 100, 0.0, lights)
        lower_right = (300, 380)                                 # away from the light
        self.assertGreater(with_night[lower_right].sum(), day_only[lower_right].sum())

    def test_off_screen_does_not_crash(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for cx, cy in [(-50, 100), (630, 470), (-999, -999), (2000, 240)]:
            draw_globe(frame, self.tex, cx, cy, 120, 0.5)


if __name__ == "__main__":
    unittest.main()
