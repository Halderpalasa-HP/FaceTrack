# -*- coding: utf-8 -*-
"""
face_track/effects.py - Effets ludiques pour FaceTrack.

Confettis, arc-en-ciel animé, flammes aux doigts, déguisements
(lunettes, couronne, moustache) et réactions aux doigts (emoji).
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

_fm = mp.solutions.face_mesh

_LEFT_EYE = sorted({i for a, b in _fm.FACEMESH_LEFT_EYE for i in (a, b)})
_RIGHT_EYE = sorted({i for a, b in _fm.FACEMESH_RIGHT_EYE for i in (a, b)})
_FACE_OVAL = sorted({i for a, b in _fm.FACEMESH_FACE_OVAL for i in (a, b)})
_TIP_BY_FINGER = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}


# ---------------------------------------------------------------- arc-en-ciel
def rainbow_bgr(speed: float = 120.0) -> Tuple[int, int, int]:
    """Couleur BGR animée (teinte HSV en rotation continue)."""
    hue = int(time.monotonic() * speed) % 180
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


# ---------------------------------------------------------------- confettis
class _Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "size")

    def __init__(self, x: float, y: float, color: Tuple[int, int, int], size: int = 4):
        self.x = x
        self.y = y
        ang = random.uniform(0.0, 2.0 * math.pi)
        sp = random.uniform(1.5, 6.5)
        self.vx = math.cos(ang) * sp
        self.vy = math.sin(ang) * sp - 2.0
        self.max_life = random.uniform(25.0, 50.0)
        self.life = self.max_life
        self.color = color
        self.size = size

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.16
        self.life -= 1.0
        self.vx *= 0.99

    @property
    def alive(self) -> bool:
        return self.life > 0.0 and self.y < 40000.0


class ParticleSystem:
    """Nuage de confettis qui suivent les mains et explosent au mouvement."""

    COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255),
              (255, 0, 255), (0, 165, 255), (200, 200, 0)]

    def __init__(self, max_particles: int = 500):
        self.particles: List[_Particle] = []
        self.max_particles = max_particles

    def burst(self, x: float, y: float, n: int = 10):
        if not (0 <= x < 1e5 and 0 <= y < 1e5 and y >= 0):
            return
        for _ in range(n):
            color = random.choice(self.COLORS)
            self.particles.append(_Particle(x, y, color))
        if len(self.particles) > self.max_particles:
            self.particles = self.particles[-self.max_particles:]

    def update(self):
        for p in self.particles:
            p.update()
        self.particles = [p for p in self.particles if p.alive]

    def draw(self, frame) -> np.ndarray:
        if not self.particles:
            return frame
        w, h = frame.shape[1], frame.shape[0]
        overlay = np.zeros_like(frame)
        for p in self.particles:
            x, y = int(p.x), int(p.y)
            if x < 0 or y < 0 or x >= w or y >= h:
                continue
            r = max(1, int(p.size * (p.life / p.max_life)))
            cv2.circle(overlay, (x, y), r, p.color, -1, cv2.LINE_AA)
        mask = np.any(overlay > 0, axis=2)
        if not mask.any():
            return frame
        out = frame.copy()
        out[mask] = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)[mask]
        return out


# ---------------------------------------------------------------- flammes
def draw_finger_flame(frame: np.ndarray, hand_points: List[Tuple[int, int]],
                      open_fingertips: List[int],
                      t: Optional[float] = None) -> np.ndarray:
    """Flammes qui dansent au bout des doigts levés."""
    t = time.monotonic() if t is None else t
    out = frame.copy()
    overlay = np.zeros_like(frame)
    for idx in open_fingertips:
        if idx >= len(hand_points):
            continue
        x, y = hand_points[idx]
        flick = 0.55 + 0.45 * math.sin(t * 14.0 + idx * 1.7)
        rad = int(14.0 * flick)
        if rad < 2:
            continue
        tip = (x, y - rad * 2)
        base = np.array([[x - rad, y], [x + rad, y]], dtype=np.int32)
        cv2.fillConvexPoly(overlay, np.vstack([base, [tip]]).astype(np.int32),
                           (0, 120, 255), cv2.LINE_AA)
        cv2.circle(overlay, (x, y), rad, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (x, y), int(rad * 0.66), (0, 100, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (x, y), int(rad * 0.3), (0, 220, 255), -1, cv2.LINE_AA)
    mask = np.any(overlay > 0, axis=2)
    if mask.any():
        out[mask] = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)[mask]
    return out


# ---------------------------------------------------------------- déguisements
class FaceCostume:
    """Accessoires draw sur le visage grâce aux landmarks (lunettes, couronne, moustache)."""

    RIM_COLOR = (30, 30, 30)
    LENS_COLOR = (245, 220, 120)
    GOLD = (0, 215, 255)
    GOLD_DARK = (0, 150, 200)
    BROWN = (40, 80, 120)
    WHITE = (255, 255, 255)

    def _eye_boxes(self, pts: List[Tuple[int, int]]):
        boxes = []
        for idx in (_LEFT_EYE, _RIGHT_EYE):
            xs = [pts[i][0] for i in idx]
            ys = [pts[i][1] for i in idx]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
        return boxes

    def glasses(self, frame: np.ndarray, pts: List[Tuple[int, int]]) -> np.ndarray:
        out = frame.copy()
        boxes = self._eye_boxes(pts)
        overlay = np.zeros_like(frame)
        for (x0, y0, x1, y1) in boxes:
            w = x1 - x0
            h = y1 - y0
            center = ((x0 + x1) // 2, (y0 + y1) // 2)
            ax, ay = int(w * 0.72), int(h * 0.9)
            cv2.ellipse(overlay, center, (ax, ay), 0, 0, 360, self.LENS_COLOR, -1)
        mask = np.any(overlay > 0, axis=2)
        out[mask] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)[mask]
        # cercles + pont + branches
        for (x0, y0, x1, y1) in boxes:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            ax, ay = int((x1 - x0) * 0.72), int((y1 - y0) * 0.9)
            cv2.ellipse(out, (cx, cy), (ax, ay), 0, 0, 360, self.RIM_COLOR, 3,
                        cv2.LINE_AA)
        c1 = ((boxes[0][0] + boxes[0][2]) // 2, (boxes[0][1] + boxes[0][3]) // 2)
        c2 = ((boxes[1][0] + boxes[1][2]) // 2, (boxes[1][1] + boxes[1][3]) // 2)
        cv2.line(out, (c1[0] + 6, c1[1]), (c2[0] - 6, c2[1]), self.RIM_COLOR, 3,
                 cv2.LINE_AA)
        # branches vers les tempes
        outer_left = pts[33] if len(pts) > 33 else (c1[0] - 30, c1[1])
        outer_right = pts[263] if len(pts) > 263 else (c2[0] + 30, c2[1])
        cv2.line(out, (boxes[0][0] - 4, (boxes[0][1] + boxes[0][3]) // 2),
                 (outer_left[0] - 8, outer_left[1]), self.RIM_COLOR, 3, cv2.LINE_AA)
        cv2.line(out, (boxes[1][2] + 4, (boxes[1][1] + boxes[1][3]) // 2),
                 (outer_right[0] + 8, outer_right[1]), self.RIM_COLOR, 3, cv2.LINE_AA)
        return out

    def crown(self, frame: np.ndarray, pts: List[Tuple[int, int]]) -> np.ndarray:
        out = frame.copy()
        oval = [pts[i] for i in _FACE_OVAL if i < len(pts)]
        if not oval:
            return out
        top = min(oval, key=lambda p: p[1])
        boxes = self._eye_boxes(pts)
        c1 = ((boxes[0][0] + boxes[0][2]) // 2, (boxes[0][1] + boxes[0][3]) // 2)
        c2 = ((boxes[1][0] + boxes[1][2]) // 2, (boxes[1][1] + boxes[1][3]) // 2)
        cx = (c1[0] + c2[0]) // 2
        base_w = max(60, int(abs(c2[0] - c1[0]) * 1.25))
        base_y = top[1] + int((c1[1] - top[1]) * 0.45)
        height = int(base_w * 0.45)
        # bandeau
        cv2.rectangle(out, (cx - base_w // 2, base_y),
                      (cx + base_w // 2, base_y + max(6, base_w // 14)),
                      self.GOLD_DARK, -1)
        # pics
        n = 5
        step = base_w // n
        for k in range(n):
            x = cx - base_w // 2 + k * step
            p_tip = (x + step // 2, base_y - height + (0 if k % 2 else height // 6))
            tri = np.array([(x, base_y), (x + step, base_y), p_tip], dtype=np.int32)
            cv2.fillConvexPoly(out, tri, self.GOLD_DARK if k % 2 else self.GOLD,
                               cv2.LINE_AA)
            cv2.circle(out, p_tip, max(2, step // 5), self.WHITE, -1, cv2.LINE_AA)
        return out

    def mustache(self, frame: np.ndarray, pts: List[Tuple[int, int]]) -> np.ndarray:
        out = frame.copy()
        if len(pts) < 278:
            return out
        nose_tip = pts[0]
        mouth_left = pts[61] if len(pts) > 61 else nose_tip
        mouth_right = pts[291] if len(pts) > 291 else nose_tip
        mouth_w = max(30, int(abs(mouth_right[0] - mouth_left[0])))
        cy = nose_tip[1] + 4
        half = mouth_w // 2
        for s in (-1, 1):
            ex = nose_tip[0] + s * (half // 2)
            cv2.ellipse(out, (ex, cy), (half, int(mouth_w * 0.22)), 0, 15, 165,
                        self.BROWN, -1)
        return out


# ---------------------------------------------------------------- réactions
REACTIONS_FR: Dict[int, str] = {
    0: "✊",
    1: "☝️",
    2: "✌️",
    3: "🤟",
    4: "🖖",
    5: "🖐️",
}

_EMOJI_FONT_PATH = "C:/Windows/Fonts/seguiemj.ttf"


def draw_finger_reaction(frame: np.ndarray, count: int,
                         position: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Affiche un emoji géant correspondant au nombre de doigts levés."""
    emoji = REACTIONS_FR.get(count)
    if emoji is None:
        return frame
    try:
        from PIL import Image as PILImage, ImageDraw, ImageFont
        size = int(frame.shape[0] * 0.4)
        font = ImageFont.truetype(_EMOJI_FONT_PATH, size)
        img = PILImage.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.text((size, size), emoji, font=font, anchor="mm", embedded_color=True)
        bbox = img.getbbox()
        if not bbox:
            return frame
        img = img.crop(bbox)
        rgba = np.array(img)
        if rgba.shape[2] != 4:
            return frame
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = (rgba[:, :, 3] / 255.0)[:, :, None]
        if position is None:
            pos_x = frame.shape[1] - bgr.shape[1] - 20
            pos_y = 20
        else:
            pos_x, pos_y = position
        out = frame.copy()
        x0 = max(0, pos_x)
        y0 = max(0, pos_y)
        h_src = bgr.shape[0] - max(0, -pos_y)
        w_src = bgr.shape[1] - max(0, -pos_x)
        if h_src <= 0 or w_src <= 0:
            return frame
        y1 = min(frame.shape[0], y0 + h_src)
        x1 = min(frame.shape[1], x0 + w_src)
        region = out[y0:y1, x0:x1]
        a = alpha[:h_src, :w_src]
        out[y0:y1, x0:x1] = (region.astype(np.float32) * (1 - a) +
                             bgr[:h_src, :w_src].astype(np.float32) * a)
        return np.clip(out, 0, 255).astype(np.uint8)
    except Exception:
        return frame