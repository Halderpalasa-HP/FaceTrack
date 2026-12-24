# -*- coding: utf-8 -*-
"""
face_track/hand/detector.py - Détection des mains + landmarks via MediaPipe Hands.
API stable mp.solutions (compatible mediapipe>=0.10.9).
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp

_mp_hands = mp.solutions.hands
_mp_drawing = mp.solutions.drawing_utils


class HandDetector:
    """Hands: détection 1-2 mains + 21 landmarks chacune."""

    # Indice des points (identique à mp.solutions.hands)
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    FINGER_TIP_IDS = [THUMB_TIP, INDEX_FINGER_TIP, MIDDLE_FINGER_TIP,
                      RING_FINGER_TIP, PINKY_TIP]
    FINGER_MCP_IDS = [THUMB_MCP, INDEX_FINGER_MCP, MIDDLE_FINGER_MCP,
                      RING_FINGER_MCP, PINKY_MCP]

    def __init__(self, max_num_hands: int = 2, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        self._hands = _mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, image_rgb: np.ndarray):
        """Retourne les résultats Hands sur une image RGB."""
        return self._hands.process(image_rgb)

    def landmarks_to_pixels(self, hand_landmarks: mp.solutions.hands.HandLandmarks,
                            image_shape: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Landmarks normalisés → pixels."""
        h, w = image_shape[:2]
        return [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

    def hands_to_pixels(self, results, image_shape: Tuple[int, int]) -> List[List[Tuple[int, int]]]:
        """Retourne une liste par main de landmarks pixels."""
        h, w = image_shape[:2]
        out = []
        if not results.multi_hand_landmarks:
            return out
        for hand_landmarks in results.multi_hand_landmarks:
            out.append([(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark])
        return out

    @staticmethod
    def _handedness_name(h) -> str:
        """Extrait le nom de main ('Right'/'Left') quel que soit le format mediapipe."""
        try:
            if hasattr(h, "category_name"):
                return h.category_name
            if hasattr(h, "label"):
                return h.label
            cat = getattr(h, "category", None)
            if cat is not None:
                if hasattr(cat, "category_name"):
                    return cat.category_name
                if hasattr(cat, "label"):
                    return cat.label
        except Exception:
            pass
        return "Unknown"

    def get_handedness(self, results) -> List[str]:
        """Retourne la liste 'Right'/'Left' par main détectée."""
        if not results.multi_handedness:
            return []
        return [HandDetector._handedness_name(h) for h in results.multi_handedness]

    @staticmethod
    def draw_landmarks(image_bgr: np.ndarray, hand_landmarks: mp.solutions.hands.HandLandmarks,
                       drawing_spec=None, connection_spec=None):
        _mp_drawing.draw_landmarks(image_bgr, hand_landmarks, _mp_hands.HAND_CONNECTIONS,
                                   drawing_spec, connection_spec)

    def close(self):
        self._hands.close()
