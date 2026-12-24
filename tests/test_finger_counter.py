# -*- coding: utf-8 -*-
"""Tests du comptage de doigts (face_track.hand.finger_counter)."""

import unittest

import numpy as np

from face_track.hand.finger_counter import FingerCounter


def _open_hand() -> list:
    """Main ouverte : 5 doigts tendus, pouce écarté. (image : y vers le bas)"""
    return [
        (300, 400),   # 0  wrist
        (270, 360),   # 1  thumb_cmc
        (250, 345),   # 2  thumb_mcp
        (235, 330),   # 3  thumb_ip
        (204, 300),   # 4  thumb_tip (écarté en haut-gauche)
        (290, 330),   # 5  index_mcp
        (290, 295),   # 6  index_pip
        (290, 270),   # 7  index_dip
        (290, 250),   # 8  index_tip
        (310, 335),   # 9  middle_mcp
        (310, 295),   # 10 middle_pip
        (310, 268),   # 11 middle_dip
        (310, 245),   # 12 middle_tip
        (330, 340),   # 13 ring_mcp
        (330, 305),   # 14 ring_pip
        (330, 280),   # 15 ring_dip
        (330, 260),   # 16 ring_tip
        (350, 350),   # 17 pinky_mcp
        (350, 320),   # 18 pinky_pip
        (350, 300),   # 19 pinky_dip
        (350, 285),   # 20 pinky_tip
    ]


def _fist() -> list:
    """Poing fermé : tous les doigts repliés, pouce croisé contre l'index."""
    return [
        (300, 400),   # 0  wrist
        (270, 355),   # 1  thumb_cmc
        (255, 345),   # 2  thumb_mcp
        (270, 350),   # 3  thumb_ip
        (290, 355),   # 4  thumb_tip (replié vers l'index)
        (300, 330),   # 5  index_mcp
        (295, 345),   # 6  index_pip
        (290, 348),   # 7  index_dip
        (285, 350),   # 8  index_tip
        (310, 335),   # 9  middle_mcp
        (308, 350),   # 10 middle_pip
        (304, 352),   # 11 middle_dip
        (300, 353),   # 12 middle_tip
        (325, 340),   # 13 ring_mcp
        (322, 350),   # 14 ring_pip
        (320, 353),   # 15 ring_dip
        (318, 355),   # 16 ring_tip
        (335, 348),   # 17 pinky_mcp
        (332, 352),   # 18 pinky_pip
        (328, 355),   # 19 pinky_dip
        (326, 356),   # 20 pinky_tip
    ]


def _peace() -> list:
    """Signe 'peace' : index + majeur tendus, autres repliés."""
    return [
        (300, 400),   # 0  wrist
        (272, 358),   # 1  thumb_cmc
        (255, 345),   # 2  thumb_mcp
        (252, 330),   # 3  thumb_ip
        (255, 318),   # 4  thumb_tip (collé, replié)
        (290, 330),   # 5  index_mcp
        (290, 295),   # 6  index_pip
        (290, 270),   # 7  index_dip
        (290, 250),   # 8  index_tip
        (310, 335),   # 9  middle_mcp
        (310, 295),   # 10 middle_pip
        (310, 268),   # 11 middle_dip
        (310, 245),   # 12 middle_tip
        (330, 340),   # 13 ring_mcp
        (328, 348),   # 14 ring_pip
        (325, 351),   # 15 ring_dip
        (322, 355),   # 16 ring_tip
        (345, 352),   # 17 pinky_mcp
        (343, 355),   # 18 pinky_pip
        (340, 357),   # 19 pinky_dip
        (338, 358),   # 20 pinky_tip
    ]


class TestFingerCounter(unittest.TestCase):

    def setUp(self):
        self.counter = FingerCounter()

    def test_open_hand_counts_five(self):
        result = self.counter.count_fingers(_open_hand())
        self.assertEqual(result["count"], 5)
        self.assertTrue(all(result["states"].values()))

    def test_fist_counts_zero(self):
        result = self.counter.count_fingers(_fist())
        self.assertEqual(result["count"], 0)
        self.assertFalse(any(result["states"].values()))

    def test_peace_counts_two(self):
        result = self.counter.count_fingers(_peace())
        self.assertEqual(result["count"], 2)
        self.assertTrue(result["states"]["index"])
        self.assertTrue(result["states"]["middle"])
        self.assertFalse(result["states"]["ring"])
        self.assertFalse(result["states"]["pinky"])
        self.assertFalse(result["states"]["thumb"])

    def test_short_landmarks_returns_empty(self):
        result = self.counter.count_fingers([(1, 2), (3, 4)])
        self.assertEqual(result, {"states": {}, "count": 0})

    def test_thresholds_configurable_make_closed_hand_open(self):
        # open_ratio très bas : autorise les doigts repliés comme ouverts.
        lax = FingerCounter(open_ratio=0.1)
        result = lax.count_fingers(_fist())
        # Les pointes repliées restent proches des MCP, ratio 0.1*paume~6px.
        # Les distances > 6px (index, pouce) deviennent "ouvertes".
        self.assertGreater(result["count"], 0)

    def test_open_ratio_high_closes_fingers(self):
        strict = FingerCounter(open_ratio=2.0, thumb_angle_deg=179.0)
        result = strict.count_fingers(_open_hand())
        self.assertEqual(result["count"], 0)


if __name__ == "__main__":
    unittest.main()