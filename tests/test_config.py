# -*- coding: utf-8 -*-
"""Tests du chargement de configuration (face_track.config)."""

import os
import tempfile
import unittest

from face_track.config import Config, load_config


class TestConfig(unittest.TestCase):

    def _write_yaml(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(os.remove, path)
        return path

    def test_get_scalar(self):
        path = self._write_yaml("face:\n  max_num_faces: 2\nhand:\n  max_num_hands: 3\n")
        cfg = load_config(path)
        self.assertEqual(cfg.get("face.max_num_faces"), 2)
        self.assertEqual(cfg.get("hand.max_num_hands"), 3)

    def test_get_default_when_missing(self):
        path = self._write_yaml("face:\n  max_num_faces: 1\n")
        cfg = load_config(path)
        self.assertEqual(cfg.get("face.inconnu", 42), 42)
        self.assertEqual(cfg.get("vide", "x"), "x")

    def test_get_list_value(self):
        path = self._write_yaml("face:\n  mask:\n    color: [10, 20, 30]\n")
        cfg = load_config(path)
        self.assertEqual(cfg.get("face.mask.color"), [10, 20, 30])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_config("fichier_inexistant.yaml")

    def test_getitem_and_contains(self):
        cfg = Config({"a": {"b": 1}})
        self.assertIn("a", cfg)
        self.assertNotIn("z", cfg)
        self.assertEqual(cfg["a"]["b"], 1)

    def test_data_is_a_copy(self):
        cfg = Config({"a": 1})
        d = cfg.data
        d["a"] = 99
        self.assertEqual(cfg.get("a", None), 1)

    def test_default_project_config_loads(self):
        # Le config.yaml de la racine doit exister et charger.
        from face_track.config import _DEFAULT_CONFIG_PATH
        self.assertTrue(os.path.exists(_DEFAULT_CONFIG_PATH))
        cfg = load_config()
        self.assertIsNotNone(cfg.get("face.max_num_faces"))
        self.assertIsNotNone(cfg.get("hand.finger.open_ratio"))


if __name__ == "__main__":
    unittest.main()