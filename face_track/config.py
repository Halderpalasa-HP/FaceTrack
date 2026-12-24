# -*- coding: utf-8 -*-
"""
face_track/config.py
Chargement de la configuration depuis config.yaml.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


class Config:
    """
    Wrapper léger autour d'un dictionnaire de configuration.
    """

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def get(self, key: str, default: Any = None) -> Any:
        """Accès pointé : 'face.min_detection_confidence'."""
        keys = key.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    @property
    def data(self) -> Dict[str, Any]:
        return dict(self._data)


def load_config(path: Optional[str] = None) -> Config:
    """
    Charge le fichier de configuration.
    Si path est None, utilise config.yaml à la racine du projet.
    """
    if path is None:
        path = str(_DEFAULT_CONFIG_PATH)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration introuvable : {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)
