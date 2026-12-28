"""Defensive formation line classification from 2D pitch coordinates."""

from __future__ import annotations

from typing import Any

import numpy as np


def classify_defensive_lines(
    players_2d: np.ndarray | list[list[float]],
    defending_side: str = "left",
) -> dict[str, Any]:
    """Classify defending players into defensive, midfield, and attacking lines.

    Splits the horizontal span between the deepest and highest defending outfield
    players into three equal longitudinal thirds, ordered relative to the defended goal.
    """
    side = defending_side.lower()
    if side not in ("left", "right"):
        raise ValueError("defending_side must be 'left' or 'right'.")

    pts = np.asarray(players_2d, dtype=np.float64)
    if pts.size == 0:
        return {
            "formation": "0-0-0",
            "defenders": [],
            "midfielders": [],
            "forwards": [],
        }
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("players_2d must have shape (N, 2).")

    if len(pts) == 1:
        single = [{"x": float(pts[0, 0]), "y": float(pts[0, 1])}]
        return {
            "formation": "1-0-0",
            "defenders": single,
            "midfielders": [],
            "forwards": [],
        }

    xs = pts[:, 0]
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    third = (max_x - min_x) / 3.0
    limit_1 = min_x + third
    limit_2 = min_x + 2.0 * third

    group_left: list[dict[str, float]] = []
    group_mid: list[dict[str, float]] = []
    group_right: list[dict[str, float]] = []

    for x_val, y_val in pts:
        entry = {"x": float(x_val), "y": float(y_val)}
        if x_val <= limit_1:
            group_left.append(entry)
        elif x_val <= limit_2:
            group_mid.append(entry)
        else:
            group_right.append(entry)

    if side == "left":
        defenders, midfielders, forwards = group_left, group_mid, group_right
    else:
        defenders, midfielders, forwards = group_right, group_mid, group_left

    defenders.sort(key=lambda p: p["y"])
    midfielders.sort(key=lambda p: p["y"])
    forwards.sort(key=lambda p: p["y"])

    formation = f"{len(defenders)}-{len(midfielders)}-{len(forwards)}"
    return {
        "formation": formation,
        "defenders": defenders,
        "midfielders": midfielders,
        "forwards": forwards,
    }
