"""Player detection (YOLOv8x-seg), Otsu/HSV jersey masking, and K-Means team clustering."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans

# COCO class ID for person (excludes vehicles such as class 2 = car)
COCO_PERSON_CLASS_ID = 0

# Default green turf range in OpenCV HSV space
PITCH_HSV_LOW = np.array([35, 40, 40], dtype=np.uint8)
PITCH_HSV_HIGH = np.array([85, 255, 255], dtype=np.uint8)


def extract_jersey_color(
    crop_bgr: np.ndarray,
    seg_mask: np.ndarray | None = None,
    use_otsu: bool = True,
) -> np.ndarray:
    """Extract the dominant BGR jersey color after pitch removal and optional Otsu thresholding.

    When a YOLOv8x-seg binary instance mask is supplied, it is intersected with the
    non-pitch mask so background spectators and turf are excluded before clustering.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros(3, dtype=np.float64)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    pitch_mask = cv2.inRange(hsv, PITCH_HSV_LOW, PITCH_HSV_HIGH)
    player_mask = cv2.bitwise_not(pitch_mask)

    if seg_mask is not None:
        mask_u8 = (np.asarray(seg_mask) > 0).astype(np.uint8) * 255
        if mask_u8.shape != player_mask.shape:
            mask_u8 = cv2.resize(
                mask_u8,
                (player_mask.shape[1], player_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        player_mask = cv2.bitwise_and(player_mask, mask_u8)

    candidate_pixels = crop_bgr[player_mask == 255]
    if len(candidate_pixels) < 5:
        return np.zeros(3, dtype=np.float64)

    selected_pixels = candidate_pixels
    if use_otsu:
        # Apply Otsu thresholding on HSV saturation/value inside the player region
        # to isolate foreground jersey pixels from dark shadows or desaturated gear.
        sat_vals = hsv[:, :, 1][player_mask == 255]
        if np.unique(sat_vals).size >= 2:
            otsu_thresh, _ = cv2.threshold(
                sat_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            fg_mask = sat_vals >= otsu_thresh
            if int(np.sum(fg_mask)) >= 5:
                selected_pixels = candidate_pixels[fg_mask]

    kmeans = KMeans(n_clusters=1, n_init=10, random_state=42)
    kmeans.fit(selected_pixels.astype(np.float64))
    return kmeans.cluster_centers_[0].astype(np.float64)


def cluster_teams(
    player_colors: np.ndarray | list[np.ndarray],
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[np.ndarray, int, int]:
    """Cluster player jersey colors into two dominant teams plus outliers (e.g. referees).

    Returns ``(labels, team_a_id, team_b_id)`` where ``team_a_id`` and ``team_b_id``
    are the two largest clusters.
    """
    colors = np.asarray(player_colors, dtype=np.float64)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("player_colors must have shape (N, 3).")
    n_samples = len(colors)
    if n_samples == 0:
        return np.array([], dtype=int), 0, 1
    if n_samples == 1:
        return np.array([0], dtype=int), 0, 1

    k = min(n_clusters, n_samples)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(colors)

    counts = {cid: int(np.sum(labels == cid)) for cid in range(k)}
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    team_a = ordered[0][0]
    team_b = ordered[1][0] if len(ordered) > 1 else team_a
    return labels.astype(int), int(team_a), int(team_b)


def detect_players_yolo(
    image_bgr: np.ndarray,
    model_path: str = "yolov8x-seg.pt",
    conf: float = 0.25,
    use_otsu: bool = True,
) -> list[dict[str, Any]]:
    """Detect players using YOLOv8x-seg instance segmentation and assign team IDs.

    Filters strictly to COCO class ``0`` (``person``). Uses lazy import of
    ``ultralytics`` so non-inference utilities and unit tests stay lightweight.
    """
    from ultralytics import YOLO  # Lazy import to avoid heavy dependency at import time

    model = YOLO(model_path)
    results = model.predict(image_bgr, conf=conf, verbose=False)
    if not results:
        return []

    first = results[0]
    h_img, w_img = image_bgr.shape[:2]
    has_masks = getattr(first, "masks", None) is not None and first.masks is not None
    raw_masks = first.masks.data.cpu().numpy() if has_masks else None

    boxes: list[list[int]] = []
    colors: list[np.ndarray] = []

    for idx, box in enumerate(first.boxes):
        cls_id = int(box.cls[0])
        if cls_id != COCO_PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        crop = image_bgr[y1:y2, x1:x2]
        seg_crop = None
        if raw_masks is not None and idx < len(raw_masks):
            full_mask = cv2.resize(
                raw_masks[idx].astype(np.uint8),
                (w_img, h_img),
                interpolation=cv2.INTER_NEAREST,
            )
            seg_crop = full_mask[y1:y2, x1:x2]

        boxes.append([x1, y1, x2, y2])
        colors.append(extract_jersey_color(crop, seg_mask=seg_crop, use_otsu=use_otsu))

    if not boxes:
        return []

    labels, team_a, team_b = cluster_teams(colors, n_clusters=3, random_state=42)
    players: list[dict[str, Any]] = []
    for box_xyxy, team_id in zip(boxes, labels):
        if team_id in (team_a, team_b):
            x1, _, x2, y2 = box_xyxy
            players.append(
                {
                    "box": box_xyxy,
                    "team": int(team_id),
                    "team_slot": 0 if team_id == team_a else 1,
                    "foot_point": [float((x1 + x2) / 2.0), float(y2)],
                }
            )
    return players
