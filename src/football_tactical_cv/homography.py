"""Projective 2D homography (DLT / RANSAC) for broadcast-to-pitch projection."""

from __future__ import annotations

import cv2
import numpy as np


def compute_homography_dlt(
    src_points: np.ndarray | list[list[float]],
    dst_points: np.ndarray | list[list[float]],
    ransac_threshold: float | None = None,
) -> np.ndarray:
    """Compute a 3x3 homography matrix mapping broadcast pixels to 2D pitch coordinates.

    Uses Direct Linear Transform (DLT) for exactly 4 correspondences and optionally
    RANSAC when more than 4 correspondences are supplied.
    """
    src = np.asarray(src_points, dtype=np.float32)
    dst = np.asarray(dst_points, dtype=np.float32)

    if src.ndim != 2 or src.shape[1] != 2 or dst.ndim != 2 or dst.shape[1] != 2:
        raise ValueError("src_points and dst_points must have shape (N, 2).")
    if len(src) != len(dst):
        raise ValueError("src_points and dst_points must contain the same number of points.")
    if len(src) < 4:
        raise ValueError("At least 4 point correspondences are required to compute a homography.")

    if len(src) > 4 and ransac_threshold is not None:
        matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_threshold)
    else:
        matrix, _ = cv2.findHomography(src, dst, method=0)

    if matrix is None:
        raise ValueError("Homography computation failed (degenerate or collinear point set).")
    return matrix.astype(np.float64)


def project_points(
    points: np.ndarray | list[list[float]],
    homography_matrix: np.ndarray,
) -> np.ndarray:
    """Project (N, 2) broadcast image points onto 2D pitch coordinates."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    h_mat = np.asarray(homography_matrix, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError("homography_matrix must have shape (3, 3).")

    transformed = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), h_mat)
    return transformed.reshape(-1, 2).astype(np.float64)
