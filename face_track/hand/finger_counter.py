# -*- coding: utf-8 -*-
"""
face_track/hand/finger_counter.py - Comptage des doigts ouverts/fermés.

Méthode robuste (indépendante de l'orientation de la main) :
    - 4 doigts (index, majeur, annulaire, auriculaire) : un doigt est ouvert
      si la distance tip-MCP dépasse un ratio de la taille de la paume
      (poignet -> MCP du majeur).
    - Pouce : on mesure l'angle entre la direction du pouce (tip -> IP) et la
      direction de la paume (MCP pouce -> MCP index). Si cet angle dépasse un
      seuil, le pouce est déclaré ouvert (pouce écarté de la paume).
"""

from typing import Dict, List, Tuple

import numpy as np


class FingerCounter:
    """Comptage de doigts à partir des landmarks de la main (liste pixels)."""

    # Indices des landmarks (standard MediaPipe Hands, 21 points).
    WRIST = 0
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_TIP = 20

    # (tip, mcp) pour les 4 doigts "longs".
    FINGERS = [
        ("index", INDEX_FINGER_TIP, INDEX_FINGER_MCP),
        ("middle", MIDDLE_FINGER_TIP, MIDDLE_FINGER_MCP),
        ("ring", RING_FINGER_TIP, RING_FINGER_MCP),
        ("pinky", PINKY_TIP, PINKY_MCP),
    ]

    FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]

    def __init__(self, open_ratio: float = 0.55, thumb_angle_deg: float = 70.0,
                 min_hand_size: float = 10.0):
        self.open_ratio = open_ratio
        self.thumb_angle_deg = thumb_angle_deg
        self.min_hand_size = min_hand_size

    @staticmethod
    def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _palm_size(self, landmarks: List[Tuple[int, int]]) -> float:
        """Taille de référence : distance poignet -> MCP du majeur."""
        wrist = landmarks[self.WRIST]
        middle_mcp = landmarks[self.MIDDLE_FINGER_MCP]
        return self._distance(wrist, middle_mcp)

    def _finger_open(self, landmarks: List[Tuple[int, int]], palm: float,
                     tip_idx: int, mcp_idx: int, open_ratio: float) -> bool:
        """Doigt ouvert si tip s'éloigne du MCP d'au moins open_ratio * paume."""
        tip = landmarks[tip_idx]
        mcp = landmarks[mcp_idx]
        dist = self._distance(tip, mcp)
        return dist > open_ratio * palm

    def _thumb_open(self, landmarks: List[Tuple[int, int]], palm: float) -> bool:
        """Pouce ouvert si l'angle pointe/paume dépasse le seuil configuré."""
        tip = landmarks[self.THUMB_TIP]
        ip = landmarks[self.THUMB_IP]
        thumb_mcp = landmarks[self.THUMB_MCP]
        index_mcp = landmarks[self.INDEX_FINGER_MCP]

        v_thumb = (tip[0] - ip[0], tip[1] - ip[1])
        v_palm = (index_mcp[0] - thumb_mcp[0], index_mcp[1] - thumb_mcp[1])

        dt = v_thumb[0] * v_palm[0] + v_thumb[1] * v_palm[1]
        cross = v_thumb[0] * v_palm[1] - v_thumb[1] * v_palm[0]
        angle_deg = float(np.degrees(np.arctan2(abs(cross), dt)))
        return angle_deg > self.thumb_angle_deg

    def count_fingers(self, landmarks: List[Tuple[int, int]]) -> Dict:
        """
        Retourne un dictionnaire :
            states : {nom_doigt: bool (ouvert/fermé)}
            count  : nombre de doigts ouverts
        """
        if len(landmarks) < 21:
            return {"states": {}, "count": 0}

        palm = max(self._palm_size(landmarks), self.min_hand_size)
        open_ratio = self.open_ratio

        states = {}
        count = 0

        thumb_open = self._thumb_open(landmarks, palm)
        states["thumb"] = thumb_open
        if thumb_open:
            count += 1

        for name, tip_idx, mcp_idx in self.FINGERS:
            open_state = self._finger_open(landmarks, palm, tip_idx, mcp_idx, open_ratio)
            states[name] = open_state
            if open_state:
                count += 1

        return {"states": states, "count": count}