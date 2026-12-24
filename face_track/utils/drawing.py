# -*- coding: utf-8 -*-
"""
face_track/utils/drawing.py
Affichage / dessin des résultats : masque faciau, landmarks, doigts, compte.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2


def draw_finger_count(image_bgr: np.ndarray, count: int, position: Tuple[int, int] = (10, 40),
                      color: Tuple[int, int, int] = (0, 255, 0), scale: float = 1.2,
                      thickness: int = 3, label: Optional[str] = None) -> np.ndarray:
    """Affiche le nombre de doigts dans un coin."""
    out = image_bgr.copy()
    text = f"Doigts: {count}" if label is None else f"{label}: {count}"
    cv2.putText(out, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
                cv2.LINE_AA)
    return out


def draw_hand_landmarks(image_bgr: np.ndarray, landmarks: List[Tuple[int, int]],
                        connections: Optional[List[Tuple[int, int]]] = None,
                        color: Tuple[int, int, int] = (0, 255, 255),
                        tip_color: Tuple[int, int, int] = (0, 0, 255),
                        point_radius: int = 3, thickness: int = 2):
    """Dessine des points + connexions basiques (compatible MVP land.)"""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    # Points
    for (x, y) in landmarks:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(out, (x, y), point_radius, color, -1)
    # Connexions
    if connections:
        for a, b in connections:
            if a < len(landmarks) and b < len(landmarks):
                pa, pb = landmarks[a], landmarks[b]
                if (0 <= pa[0] < w and 0 <= pa[1] < h and
                        0 <= pb[0] < w and 0 <= pb[1] < h):
                    cv2.line(out, pa, pb, color, thickness)
    # Marque les extrémités (doigts)
    tip_indices = [4, 8, 12, 16, 20]
    for ti in tip_indices:
        if ti < len(landmarks):
            x, y = landmarks[ti]
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(out, (x, y), point_radius + 2, tip_color, -1)
    return out


FINGER_NAMES_FR = {
    "thumb": "Pouce",
    "index": "Index",
    "middle": "Majeur",
    "ring": "Annulaire",
    "pinky": "Auriculaire",
}


def draw_finger_state(image_bgr: np.ndarray, states: Dict[str, bool],
                      position: Tuple[int, int] = (10, 80),
                      open_color=(0, 255, 0), closed_color=(0, 0, 200),
                      font_scale=0.7, thickness=2):
    """Diagramme textuel des doigts ouverts/fermés."""
    out = image_bgr.copy()
    y = position[1]
    for name, is_open in states.items():
        color = open_color if is_open else closed_color
        state = "OUVERT" if is_open else "FERMÉ"
        label = FINGER_NAMES_FR.get(name, name)
        cv2.putText(out, f"{label:>10}: {state}", (position[0], y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        y += 26
    return out


def draw_face_bbox(image_bgr: np.ndarray, bbox: Tuple[int, int, int, int],
                   color: Tuple[int, int, int] = (255, 0, 0), thickness: int = 2,
                   label: str = "Visage") -> np.ndarray:
    """Dessine une boîte englobante autour du visage."""
    out = image_bgr.copy()
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    cv2.putText(out, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness,
                cv2.LINE_AA)
    return out


def draw_tracker_info(image_bgr: np.ndarray, summary: Dict[str, object],
                      position: Tuple[int, int] = (10, 60),
                      color: Tuple[int, int, int] = (0, 255, 255),
                      font_scale: float = 0.55, thickness: int = 1,
                      line_spacing: int = 20) -> np.ndarray:
    """Affiche direction, zone écran et vitesse fournis par HandTracker."""
    out = image_bgr.copy()
    y = position[1]
    for line in _tracker_lines(summary):
        if line:
            cv2.putText(out, line, (position[0], y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
            y += line_spacing
    return out


def _tracker_lines(summary: Dict[str, object]):
    if "direction" in summary and summary["direction"]:
        yield f"Direction: {summary['direction']}"
    if "zone" in summary and summary["zone"]:
        yield f"Zone: {summary['zone']}"
    if "speed" in summary and summary["speed"] is not None:
        yield f"Vitesse: {summary['speed']:.1f} px/frame"


def stack_side_by_side(left: np.ndarray, right: np.ndarray,
                       scale: float = 1.0) -> np.ndarray:
    """Superpose deux images côte à côte."""
    if scale != 1.0:
        left = cv2.resize(left, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h = max(left.shape[0], right.shape[0])
    canvas = np.zeros((h, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    return canvas
