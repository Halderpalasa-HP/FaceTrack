# -*- coding: utf-8 -*-
"""Tests du masque facial (face_track.face.mask)."""

import unittest

import numpy as np

from face_track.face.mask import FaceMask


class TestFaceMask(unittest.TestCase):

    def test_convex_hull_mask_fills_region(self):
        shape = (100, 100)
        square = [(20, 20), (80, 20), (80, 80), (20, 80)]
        mask = FaceMask.convex_hull_mask(shape, square)
        self.assertEqual(mask.shape, shape)
        self.assertEqual(mask.dtype, np.uint8)
        # Zone intérieure pleine, extérieure vide.
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[1, 1], 0)
        self.assertEqual(int(mask.sum()), 61 * 61 * 255)

    def test_landmarks_to_mask_with_indices(self):
        shape = (100, 100)
        points = [(0, 0)] * 100 + [(30, 30), (70, 30), (70, 70), (30, 70)]
        # Seuls les 4 derniers points (rectangle) sont utilisés.
        mask = FaceMask.landmarks_to_mask(shape, points, indices=[100, 101, 102, 103])
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[5, 5], 0)

    def test_apply_solid_color(self):
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:40, 10:40] = 255
        f = FaceMask(color=(0, 0, 255), opacity=1.0, blur_ksize=None)
        out = f.apply(img, mask)
        # Opacité 1.0 : la couleur remplace l'image.
        self.assertTrue(np.all(out[20, 20] == (0, 0, 255)))
        self.assertTrue(np.all(out[2, 2] == (0, 0, 0)))

    def test_apply_opacity_blends(self):
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:40, 10:40] = 255
        f = FaceMask(color=(0, 0, 255), opacity=0.5, blur_ksize=None)
        out = f.apply(img, mask)
        # Couleur (BGR) : (0,0,255) → canal rouge 50% = ~127.
        self.assertLessEqual(abs(int(out[20, 20, 2]) - 127), 1)

    def test_extract_roi(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        points = [(30, 30), (70, 30), (70, 70), (30, 70)]
        roi = FaceMask.extract_roi(img, points, padding=5)
        self.assertEqual(roi.shape, (50, 50, 3))


if __name__ == "__main__":
    unittest.main()