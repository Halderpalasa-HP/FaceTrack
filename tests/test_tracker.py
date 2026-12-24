# -*- coding: utf-8 -*-
"""Tests du suivi de main (face_track.hand.tracker)."""

import unittest

from face_track.hand.tracker import HandTracker


class TestHandTracker(unittest.TestCase):

    def test_position_and_speed(self):
        tr = HandTracker(smoothing_window=5, move_threshold=5.0)
        self.assertIsNone(tr.current_position())
        self.assertIsNone(tr.velocity())
        self.assertIsNone(tr.speed())

        tr.update((10, 10))
        self.assertEqual(tr.current_position(), (10, 10))
        tr.update((15, 10))   # (5, 0)
        self.assertEqual(tr.velocity(), (5.0, 0.0))
        self.assertAlmostEqual(tr.speed(), 5.0)

    def test_smoothed_position(self):
        tr = HandTracker(smoothing_window=3)
        tr.update((0, 0))
        tr.update((2, 2))
        tr.update((4, 4))
        x, y = tr.smoothed_position()
        self.assertAlmostEqual(x, 2.0)
        self.assertAlmostEqual(y, 2.0)

    def test_direction_right(self):
        tr = HandTracker(smoothing_window=3, move_threshold=2.0)
        tr.update((10, 10))
        tr.update((15, 10))
        tr.update((20, 10))
        self.assertEqual(tr.direction(), "droite")

    def test_direction_up(self):
        tr = HandTracker(smoothing_window=3, move_threshold=2.0)
        tr.update((10, 20))
        tr.update((10, 15))
        tr.update((10, 10))
        self.assertEqual(tr.direction(), "haut")

    def test_direction_stop(self):
        tr = HandTracker(smoothing_window=3, move_threshold=5.0)
        tr.update((10, 10))
        tr.update((11, 10))
        tr.update((12, 10))   # vitesse ~2 px/frame < seuil 5
        self.assertEqual(tr.direction(), "arrêt")
        self.assertFalse(tr.is_moving())

    def test_is_moving_threshold(self):
        tr = HandTracker(smoothing_window=2, move_threshold=4.0)
        tr.update((0, 0))
        tr.update((0, 6))
        self.assertTrue(tr.is_moving())
        self.assertFalse(tr.is_moving(10.0))

    def test_zone_top_right(self):
        tr = HandTracker(smoothing_window=2)
        tr.update((60, 2))
        tr.update((95, 5))
        self.assertEqual(tr.zone((100, 100)), "haut-droite")

    def test_zone_bottom_center(self):
        tr = HandTracker(smoothing_window=2)
        tr.update((50, 50))
        tr.update((50, 95))
        self.assertEqual(tr.zone((100, 100)), "bas-centre")

    def test_zone_unknown_without_data(self):
        tr = HandTracker()
        self.assertEqual(tr.zone((100, 100)), "inconnu")

    def test_gesture_summary(self):
        tr = HandTracker(smoothing_window=2, move_threshold=2.0)
        tr.update((50, 50))
        tr.update((90, 50))
        summary = tr.gesture_summary((100, 100))
        self.assertEqual(summary["direction"], "droite")
        self.assertTrue(summary["moving"])
        self.assertAlmostEqual(summary["speed"], 40.0)
        self.assertEqual(summary["zone"], "centre-droite")

    def test_window_keeps_max_points(self):
        tr = HandTracker(smoothing_window=3)
        for i in range(10):
            tr.update((i, i))
        self.assertEqual(len(tr._history), 3)

    def test_reset(self):
        tr = HandTracker(smoothing_window=2)
        tr.update((1, 1))
        tr.update((2, 2))
        tr.reset()
        self.assertIsNone(tr.current_position())
        self.assertIsNone(tr.direction())


if __name__ == "__main__":
    unittest.main()