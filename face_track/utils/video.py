# -*- coding: utf-8 -*-
"""
face_track/utils/video.py - Capture vidéo uniforme (webcam, fichier, RTSP).

Fournit une interface simple pour lire des frames BGR.
"""

from typing import Iterator, Generator, Optional, Tuple
import cv2
import numpy as np


class VideoSource:
    """
    Gestionnaire de capture vidéo.

    Usage en contexte:
        with VideoSource(0) as vs:
            for frame_bgr in vs.frames():
                ...
    """

    def __init__(self, source, target_size: Optional[Tuple[int, int]] = None,
                 fps_limit: Optional[float] = None):
        self.source = source
        self.target_size = target_size
        self.fps_limit = fps_limit
        self._cap = None

    def __enter__(self):
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise IOError(f"Impossible d'ouvrir la source vidéo : {self.source}")
        return self

    def __exit__(self, *args):
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None

    def frames(self) -> Generator[np.ndarray, None, None]:
        """Générateur infini de frames BGR. S'arrête si la source est épuisée."""
        import time
        prev_time = 0.0
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            if self.target_size is not None:
                frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_AREA)

            if self.fps_limit is not None:
                curr_time = time.perf_counter()
                elapsed = curr_time - prev_time
                min_interval = 1.0 / self.fps_limit
                sleep_time = min_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                prev_time = time.perf_counter()

            yield frame

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def frame_shape(self) -> Optional[Tuple[int, int, int]]:
        if not self.is_opened:
            return None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (h, w, 3)

    @property
    def fps(self) -> float:
        if self._cap and self._cap.isOpened():
            return self._cap.get(cv2.CAP_PROP_FPS)
        return 0.0

    def release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None
