# -*- coding: utf-8 -*-
"""
face_track/pipeline/runner.py
Pipeline principal : détection faciale + masque, détection main,
comptage doigts, suivi position → affichage temps réel.

Lancement:
    python -m face_track.pipeline.runner --source 0
    python -m face_track.pipeline.runner --source video.mp4
"""

from typing import Optional, Tuple
import argparse
import datetime
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from face_track.face.detector import FaceDetector
from face_track.face.mask import FaceMask
from face_track.hand.detector import HandDetector
from face_track.hand.finger_counter import FingerCounter
from face_track.hand.tracker import HandTracker
from face_track.utils.video import VideoSource
from face_track.utils.drawing import (
    draw_finger_count,
    draw_hand_landmarks,
    draw_finger_state,
    draw_tracker_info,
    stack_side_by_side,
)
from face_track.config import load_config
# Effets ludiques (désactivés) : à réactiver si besoin
# from face_track.effects import (
#     FaceCostume,
#     ParticleSystem,
#     draw_finger_flame,
#     draw_finger_reaction,
#     rainbow_bgr,
#     _TIP_BY_FINGER,
# )


# Points de contour du visage (ovale FaceMesh) pour un masque
# qui épouse réellement la forme du visage et le suit en temps réel.
FACE_MASK_REGION_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
    127, 162, 21, 54, 103, 67, 109,
]

# Distance d'appariment (px) pour considérer que deux mains détectées
# sur des frames successives correspondent au même suivi.
HAND_REASSOCIATION_DIST = 100.0

# Enregistrement vidéo (activé par défaut).
DEFAULT_RECORD_DIR = Path("recordings")
VIDEO_CODEC = "mp4v"
VIDEO_EXT = ".mp4"
_active_writer = None


def _default_output_path() -> Path:
    DEFAULT_RECORD_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RECORD_DIR / f"FaceTrack_{stamp}{VIDEO_EXT}"


def create_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FaceTrack — Détection faciale + main (doigts + suivi)")
    p.add_argument("--source", type=str, default="0",
                   help="Source vidéo : 0 (webcam), chemin fichier, rtsp://...")
    p.add_argument("--config", type=str, default=None,
                   help="Chemin du fichier de configuration YAML")
    p.add_argument("--no-mask", action="store_true",
                   help="Désactive le masque facial")
    p.add_argument("--show-original", action="store_true",
                   help="Affiche la vidéo brute à côté du résultat")
    p.add_argument("--width", type=int, default=None,
                   help="Largeur redimensionnement")
    p.add_argument("--height", type=int, default=None,
                   help="Hauteur redimensionnement")
    p.add_argument("--fps", type=float, default=None,
                   help="Limiter les fps")
    p.add_argument("--no-display", action="store_true",
                   help="Ne pas afficher la fenêtre (traitement seul)")
    p.add_argument("--no-record", action="store_true",
                   help="Désactive l'enregistrement vidéo")
    p.add_argument("--output", type=str, default=None,
                   help="Chemin du fichier vidéo enregistré (défaut : recordings/)")
    p.add_argument("--record-fps", type=float, default=None,
                   help="FPS de l'enregistrement (défaut : FPS de la source, sinon 30)")
    # p.add_argument("--no-confetti", action="store_true",
    #                help="Désactive les confettis")
    # p.add_argument("--no-costume", action="store_true",
    #                help="Désactive le déguisement (lunettes, couronne, moustache)")
    # p.add_argument("--no-flames", action="store_true",
    #                help="Désactive les flammes aux doigts")
    # p.add_argument("--no-rainbow", action="store_true",
    #                help="Désactive le masque arc-en-ciel animé")
    # p.add_argument("--no-reactions", action="store_true",
    #                help="Désactive les réactions emoji aux doigts")
    return p


def _bbox_from_points(points: list) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return x_min, y_min, x_max - x_min, y_max - y_min


def _make_tracker(cfg) -> HandTracker:
    """Construit un HandTracker à partir de la configuration."""
    return HandTracker(
        smoothing_window=cfg.get("hand.tracker.smoothing_window", 5),
        move_threshold=cfg.get("hand.tracker.move_threshold", 5.0),
    )


def _match_trackers(current_wrists: list, previous: list, cfg,
                    max_dist: float = HAND_REASSOCIATION_DIST):
    """Affecte chaque poignet courant à un tracker existant (appariement).

    previous : liste de dicts {"tracker": HandTracker, "pos": (x, y)}.
    Retourne la liste des trackers associés dans l'ordre de current_wrists.
    Un nouveau tracker est créé si aucune correspondance n'est trouvée.
    """
    tracked: list = []
    free = list(previous)
    for wrist_xy in current_wrists:
        best = None
        best_d = max_dist
        for cand in free:
            d = float(np.hypot(cand["pos"][0] - wrist_xy[0],
                               cand["pos"][1] - wrist_xy[1]))
            if d < best_d:
                best_d = d
                best = cand
        if best is not None:
            tracker = best["tracker"]
            free.remove(best)
        else:
            tracker = _make_tracker(cfg)
        tracker.update(wrist_xy)
        tracked.append(tracker)
    return tracked


def run():
    global _active_writer
    parser = create_argument_parser()
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    cfg = load_config(args.config)

    source = args.source
    if source.isdigit():
        source = int(source)

    target_size = None
    if args.width and args.height:
        target_size = (args.width, args.height)
    elif cfg.get("video.target_size"):
        ts = cfg.get("video.target_size")
        target_size = (ts[0], ts[1])

    fps = args.fps or cfg.get("video.fps_limit")
    record = not args.no_record and cfg.get("video.record", True)

    with VideoSource(source, target_size=target_size, fps_limit=fps) as vs:
        # FPS d'enregistrement :
        # 1) explicite via --record-fps / --fps / config ;
        # 2) sinon FPS natif de la source (fichier / RTSP) ;
        # 3) sinon (webcam) FPS réellement atteint, mesuré sur quelques secondes,
        #    car le traitement est souvent plus lent que le FPS annoncé par la
        #    caméra -> sinon la vidéo enregistrée serait accélérée.
        rec_fps = args.record_fps or fps
        if rec_fps:
            calibrated_fps = float(max(1.0, rec_fps))
        elif isinstance(source, str):
            calibrated_fps = float(vs.fps or 30.0)
        else:
            calibrated_fps = None

        rec_path = args.output
        writer = None
        calib_start = None
        calib_frames = 0
        calib_target = 25
        frame_interval = None
        next_frame_time = None
        if record:
            if rec_path:
                Path(rec_path).parent.mkdir(parents=True, exist_ok=True)
                out_path = Path(rec_path)
            else:
                out_path = _default_output_path()
            print(f"Enregistrement vers : {out_path}")

        if calibrated_fps is not None:
            frame_interval = 1.0 / calibrated_fps
            next_frame_time = time.perf_counter()

        face_det = FaceDetector(
            max_num_faces=cfg.get("face.max_num_faces", 1),
            refine_landmarks=cfg.get("face.refine_landmarks", False),
            min_detection_confidence=cfg.get("face.min_detection_confidence", 0.5),
            min_tracking_confidence=cfg.get("face.min_tracking_confidence", 0.5),
        )
        mask = FaceMask(
            color=tuple(cfg.get("face.mask.color", FaceMask.DEFAULT_COLOR)),
            opacity=cfg.get("face.mask.opacity", 0.35),
            blur_ksize=cfg.get("face.mask.blur_ksize", 15),
        )

        hand_det = HandDetector(
            max_num_hands=cfg.get("hand.max_num_hands", 2),
            min_detection_confidence=cfg.get("hand.min_detection_confidence", 0.5),
            min_tracking_confidence=cfg.get("hand.min_tracking_confidence", 0.5),
        )
        finger_ctr = FingerCounter(
            open_ratio=cfg.get("hand.finger.open_ratio", 0.55),
            thumb_angle_deg=cfg.get("hand.finger.thumb_angle_deg", 70.0),
        )

        prev_trackers: list = []

        # Effets ludiques (désactivés) : à réactiver si besoin
        # effects_cfg = cfg.get("effects", {})
        # use_confetti = not args.no_confetti and effects_cfg.get("confetti", True)
        # use_costume = not args.no_costume and effects_cfg.get("costume", True)
        # use_flames = not args.no_flames and effects_cfg.get("flames", True)
        # use_rainbow = not args.no_rainbow and effects_cfg.get("rainbow", True)
        # use_reactions = not args.no_reactions and effects_cfg.get("reactions", True)
        #
        # particles = ParticleSystem()
        # costume = FaceCostume()
        # mask_rainbow_base = tuple(cfg.get("face.mask.color", FaceMask.DEFAULT_COLOR))

        print(f"FaceTrack : source={source}, target_size={target_size}, fps_limit={fps}")
        print("Appuyez sur 'q' ou ESC pour quitter.")

        show_original = args.show_original and not args.no_display

        for frame_bgr in vs.frames():
            if frame_bgr is None:
                print("Fin de flux vidéo.")
                break

            # Calibration du FPS réel (webcam) : on traite quelques frames sans
            # les enregistrer pour mesurer la vitesse atteignable.
            if record and writer is None and calibrated_fps is None:
                if calib_start is None:
                    calib_start = time.perf_counter()
                    print("Calibration du FPS en cours...")
                calib_frames += 1
                if calib_frames >= calib_target or \
                        time.perf_counter() - calib_start >= 2.5:
                    elapsed = time.perf_counter() - calib_start
                    measured = calib_frames / elapsed if elapsed > 0 else 20.0
                    calibrated_fps = max(5.0, min(measured, 60.0))
                    frame_interval = 1.0 / calibrated_fps
                    next_frame_time = time.perf_counter()
                    print(f"FPS mesurés : {calibrated_fps:.1f}")
            # Sinon, on attend le bon intervalle pour tourner à vitesse normale.
            elif frame_interval is not None:
                delay = next_frame_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                next_frame_time += frame_interval
                if next_frame_time < time.perf_counter() - 0.5:
                    next_frame_time = time.perf_counter()

            # Initialisation de l'enregistreur (taille + FPS désormais connus).
            if record and writer is None and calibrated_fps is not None:
                h, w = frame_bgr.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*VIDEO_CODEC),
                    calibrated_fps, (w, h),
                )
                _active_writer = writer
                if not writer.isOpened():
                    print(f"Erreur : impossible d'écrire {out_path}")
                    writer = None
                    _active_writer = None

            # Conversion BGR → RGB pour MediaPipe
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_out = frame_bgr.copy()

            # 1. Détection faciale + masque
            face_results = face_det.detect(frame_rgb)
            face_pixels_list = face_det.landmarks_to_pixels(face_results, frame_bgr.shape)
            face_lm_list = face_results.multi_face_landmarks or []

            for face_idx, (face_pixels, face_lm) in enumerate(zip(face_pixels_list, face_lm_list)):
                if not args.no_mask:
                    # if use_rainbow:
                    #     mask.color = rainbow_bgr()
                    # else:
                    #     mask.color = mask_rainbow_base
                    face_mask_bin = mask.landmarks_to_mask(
                        frame_bgr.shape[:2], face_pixels,
                        indices=FACE_MASK_REGION_INDICES,
                    )
                    frame_out = mask.apply(frame_out, face_mask_bin)
                    contours, _ = cv2.findContours(
                        face_mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                    )
                    if contours:
                        # contour_color = (30, 30, 30) if use_rainbow else (40, 190, 40)
                        contour_color = (40, 190, 40)
                        frame_out = cv2.drawContours(
                            frame_out, contours, -1, contour_color, 2,
                        )
                        x, y, w, h = cv2.boundingRect(contours[0])
                        cv2.putText(
                            frame_out, f"Visage #{face_idx + 1}", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, contour_color, 2,
                            cv2.LINE_AA,
                        )
                frame_out = face_det.draw_regions(frame_out, face_lm)
                # if use_costume:
                #     frame_out = costume.glasses(frame_out, face_pixels)
                #     frame_out = costume.crown(frame_out, face_pixels)
                #     frame_out = costume.mustache(frame_out, face_pixels)

            # 2. Détection main + doigts + suivi
            hand_results = hand_det.detect(frame_rgb)
            hand_px_list = hand_det.hands_to_pixels(hand_results, frame_bgr.shape)
            handedness = hand_det.get_handedness(hand_results)

            current_wrists = [
                h_pts[HandDetector.WRIST] for h_pts in hand_px_list
                if len(h_pts) > HandDetector.WRIST
            ]
            trackers = _match_trackers(current_wrists, prev_trackers, cfg)
            prev_trackers = [
                {"tracker": tr,
                 "pos": tr.current_position()}
                for tr in trackers
            ]

            block = 0
            for h_idx, h_pts in enumerate(hand_px_list):
                if len(h_pts) <= HandDetector.WRIST:
                    continue
                tracker = trackers[h_idx]
                h_name = handedness[h_idx] if h_idx < len(handedness) \
                    else f"Main {h_idx + 1}"

                # Comptage doigts
                cnt = finger_ctr.count_fingers(h_pts)
                # open_tips = [_TIP_BY_FINGER[n] for n, is_open in cnt["states"].items()
                #              if is_open and n in _TIP_BY_FINGER]

                # Effets sur la main (désactivés) : à réactiver si besoin
                # if use_flames and open_tips:
                #     frame_out = draw_finger_flame(frame_out, h_pts, open_tips)
                # if use_reactions:
                #     frame_out = draw_finger_reaction(frame_out, cnt["count"])
                # if use_confetti:
                #     if tracker.is_moving():
                #         particles.burst(*h_pts[HandDetector.WRIST], n=1)
                #         for tip in (open_tips or [HandDetector.WRIST])[:2]:
                #             particles.burst(*h_pts[tip], n=2)

                # Dessin landmarks (via utils/drawing.py)
                frame_out = draw_hand_landmarks(frame_out, h_pts,
                                                tip_color=(0, 180, 255))

                # Panneau d'infos (blocs verticaux pour éviter les chevauchements)
                y_top = 30 + block * 205
                frame_out = draw_finger_count(
                    frame_out, cnt["count"], position=(10, y_top),
                    label=f"Doigts ({h_name})",
                )
                frame_out = draw_finger_state(
                    frame_out, cnt["states"], position=(10, y_top + 40),
                )
                summary = tracker.gesture_summary(frame_bgr.shape)
                frame_out = draw_tracker_info(
                    frame_out, summary, position=(10, y_top + 175),
                )
                block += 1

            # 3. Mise à jour + rendu des confettis (désactivé)
            # if use_confetti:
            #     particles.update()
            #     frame_out = particles.draw(frame_out)

            # Affichage
            if show_original:
                display = stack_side_by_side(frame_bgr, frame_out, scale=0.7)
            else:
                display = frame_out

            if record and writer is not None:
                rec_display = display.copy()
                cv2.circle(rec_display, (30, 30), 12, (0, 0, 255), -1, cv2.LINE_AA)
                tt = datetime.datetime.now().strftime("%H:%M:%S")
                cv2.putText(rec_display, f"REC {tt}", (50, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                            cv2.LINE_AA)
                writer.write(rec_display)

            if args.no_display:
                continue

            cv2.imshow("FaceTrack — Visage + Mains", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                print("Arrêt demandé par l'utilisateur.")
                break

        cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
            _active_writer = None
            print(f"Vidéo enregistrée : {out_path}")
        face_det.close()
        hand_det.close()
        print("FaceTrack arrêté.")


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\nArrêt demandé par l'utilisateur.")
        cv2.destroyAllWindows()
        if _active_writer is not None:
            _active_writer.release()
            _active_writer = None
            print("Vidéo fermée proprement.")
        print("FaceTrack arrêté.")