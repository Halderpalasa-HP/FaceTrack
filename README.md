# Mode d'emploi — FaceTrack
# Détection faciale (masque) + Détection main / Comptage doigts / Suivi

## Ce que fait le système

- Détection faciale via MediaPipe FaceMesh.
- Application d'un masque coloré (flouté) sur le visage.
- Détection des mains (1 ou 2) via MediaPipe Hands.
- Comptage des doigts ouverts / fermés (pouce inclus, robuste à l'orientation).
- Suivi du poignet : position lissée, vitesse, direction, zone écran, mouvement/arrêt.
- Affichage temps réel avec OpenCV.

## Prérequis

- Python >= 3.9
- Une webcam ou une vidéo

## Installation

```bash
cd FaceTrack
python -m venv .venv
.\.venv\Scripts\activate   # CMD / PowerShell
# ou : source .venv/bin/activate  (Git Bash / Linux / macOS)
pip install -r requirements.txt
```

## Lancement

```bash
python -m face_track.pipeline.runner --source 0
```

options :

| Option | Description |
|--------|-------------|
| `--source` | Index caméra (0) ou chemin fichier / RTSP. |
| `--config` | Chemin vers un fichier YAML de configuration. |
| `--no-mask` | Désactive le masque facial. |
| `--show-original` | Affiche la vidéo brute à côté du résultat. |
| `--width`, `--height` | Redimensionnement. |
| `--fps` | Limite les fps pour économiser le CPU. |
| `--no-display` | Pas d'affichage (traitement seul, hors-ligne). |

## Fichiers

```
FaceTrack/
├── config.yaml              # Configuration globale
├── requirements.txt         # Dépendances Python
├── README.md               # Ce fichier
├── .gitignore
├── face_track/             # Package Python
│   ├── __init__.py
│   ├── config.py           # Chargement YAML
│   ├── pipeline/
│   │   └── runner.py       # Programme principal
│   ├── face/
│   │   ├── __init__.py
│   │   ├── detector.py     # FaceMesh (détection + landmarks)
│   │   └── mask.py         # Masque facial coloré
│   ├── hand/
│   │   ├── __init__.py
│   │   ├── detector.py     # Hands (détection + landmarks)
│   │   ├── finger_counter.py # Comptage doigts
│   │   └── tracker.py      # Suivi position poignet / vitesse
│   └── utils/
│       ├── __init__.py
│       ├── video.py        # Capture vidéo (webcam, fichier, rtsp)
│       └── drawing.py      # Dessin résultats (compte, state, bbox...)
└── tests/                  # Tests unitaires
    └── __init__.py
```

## Configuration (config.yaml)

Les paramètres modifiables (config.yaml) : seuils de confiance, taille du masque, nombre de mains, ratio d'ouverture des doigts (`hand.finger.open_ratio`), angle du pouce (`hand.finger.thumb_angle_deg`), fenêtre de lissage et seuil de vitesse du suivi (`hand.tracker.smoothing_window`, `hand.tracker.move_threshold`).

## Tests

```bash
python -m unittest discover -s tests -v
```

## Couches du code

1. **face/detector.py** : FaceMesh + conversion landmarks → pixels + dessin.
2. **face/mask.py** : Masque binaire (convex hull) → recouvrement coloré avec floutage.
3. **hand/detector.py** : Hands + landmarks pixels + handedness.
4. **hand/finger_counter.py** : Logique d'angle pour chaque doigt → ouvert/fermé.
5. **hand/tracker.py** : Historique positions → vitesse, zone écran, mouvement.
6. **pipeline/runner.py** : Boucle principale qui orchestre tout et affiche.
7. **utils/video.py** : Context manager de capture vidéo.
8. **utils/drawing.py** : Fonctions de dessin réutilisables.

## Améliorations possibles

- Ajout d'un module de prédiction personnalisée (PyTorch/TensorFlow) si besoin de classes de gestes.
- Export des statistiques (temps de réaction, doigts, zone) vers CSV/logging.
- Interface web avec Streamlit ou Gradio.
- Mode vidéo fichier avec sortie encodée (FFmpeg).

## Auteurs

Créé pour le projet FaceTrack (UTC+1).
