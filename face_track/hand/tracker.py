# -*- coding: utf-8 -*-
"""
face_track/hand/tracker.py - Suivi de la position de la main (poignet, vitesse).

À partir de l'historique des positions du poignet, calcule :
    - position courante / lissée
    - vitesse et norme de vitesse (px par frame)
    - direction de déplacement (8 directions + arrêt)
    - zone écran occupée (droite/centre/gauche, haut/centre/bas)
    - état mouvement / arrêt
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


class HandTracker:
    """Suivi position + vitesse de la main à partir des landmarks du poignet."""

    def __init__(self, smoothing_window: int = 5, move_threshold: float = 5.0):
        self.smoothing_window = max(1, int(smoothing_window))
        self.move_threshold = move_threshold
        self._history: List[Tuple[int, int]] = []
        self._stable_direction: Optional[str] = None

    def update(self, wrist_xy: Tuple[int, int]):
        """Enregistre un nouveau point poignet."""
        self._history.append(tuple(wrist_xy))
        if len(self._history) > self.smoothing_window:
            self._history.pop(0)

    def current_position(self) -> Optional[Tuple[int, int]]:
        """Dernière position connue."""
        if not self._history:
            return None
        return self._history[-1]

    def smoothed_position(self) -> Optional[Tuple[float, float]]:
        """Position moyennée sur la fenêtre de lissage."""
        if not self._history:
            return None
        xs = [p[0] for p in self._history]
        ys = [p[1] for p in self._history]
        return (float(np.mean(xs)), float(np.mean(ys)))

    def velocity(self) -> Optional[Tuple[float, float]]:
        """Vitesse (px/frame) basée sur les deux derniers points."""
        if len(self._history) < 2:
            return None
        dx = self._history[-1][0] - self._history[-2][0]
        dy = self._history[-1][1] - self._history[-2][1]
        return (float(dx), float(dy))

    def speed(self) -> Optional[float]:
        """Norme de la vitesse (px/frame)."""
        vel = self.velocity()
        if vel is None:
            return None
        return float(np.hypot(vel[0], vel[1]))

    def is_moving(self, threshold: Optional[float] = None) -> bool:
        """True si la vitesse dépasse le seuil de mouvement."""
        thresh = self.move_threshold if threshold is None else threshold
        sp = self.speed()
        return sp is not None and sp > thresh

    def direction(self, dead_zone: Optional[float] = None) -> Optional[str]:
        """Direction dominante du déplacement (8 directions).

        Retourne "arrêt" si la vitesse reste sous le seuil, sinon une
        combinaison de directions (haut, bas, gauche, droite).
        """
        vel = self.velocity()
        thresh = self.move_threshold if dead_zone is None else dead_zone
        if vel is None:
            return None
        dx, dy = vel[0], vel[1]
        if np.hypot(dx, dy) < thresh:
            self._stable_direction = None
            return "arrêt"

        dirs = []
        if abs(dy) > abs(dx) * 0.5:
            dirs.append("haut" if dy < 0 else "bas")
        if abs(dx) > abs(dy) * 0.5:
            dirs.append("gauche" if dx < 0 else "droite")
        label = "-".join(dirs) if dirs else "arrêt"
        self._stable_direction = label
        return label

    def zone(self, image_shape: Tuple[int, int]) -> str:
        """Zone écran occupée par la main, en 9 zones (droite/centre/gauche x haut/centre/bas)."""
        pos = self.smoothed_position()
        if pos is None:
            return "inconnu"
        h, w = image_shape[:2]
        x, y = pos
        if y < h / 3.0:
            vertical = "haut"
        elif y > 2.0 * h / 3.0:
            vertical = "bas"
        else:
            vertical = "centre"
        if x < w / 3.0:
            horizontal = "gauche"
        elif x > 2.0 * w / 3.0:
            horizontal = "droite"
        else:
            horizontal = "centre"
        return f"{vertical}-{horizontal}"

    def gesture_summary(self, image_shape: Tuple[int, int]) -> Dict[str, object]:
        """Résumé structuré (position, vitesse, direction, zone) pour affichage."""
        return {
            "position": self.smoothed_position(),
            "speed": self.speed(),
            "moving": self.is_moving(),
            "direction": self.direction(),
            "zone": self.zone(image_shape),
        }

    def reset(self):
        self._history.clear()
        self._stable_direction = None