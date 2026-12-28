"""Bounded Voronoi tessellation and multi-factor defensive vulnerability scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import KDTree, Voronoi

from .formation import classify_defensive_lines


def compute_bounded_voronoi(
    players_2d: np.ndarray | list[list[float]],
    pitch_shape: tuple[int, int] | tuple[int, int, int],
    margin: float = 100.0,
) -> tuple[Voronoi, tuple[float, float, float, float]]:
    """Compute a finite, bounded Voronoi diagram by mirroring defenders across box edges."""
    pts = np.asarray(players_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("At least 3 2D player positions are required to compute Voronoi cells.")

    height, width = int(pitch_shape[0]), int(pitch_shape[1])
    rect_x_min = max(0.0, float(np.min(pts[:, 0])) - margin)
    rect_x_max = min(float(width), float(np.max(pts[:, 0])) + margin)
    rect_y_min = max(0.0, float(np.min(pts[:, 1])) - margin)
    rect_y_max = min(float(height), float(np.max(pts[:, 1])) + margin)

    mirrored: list[list[float]] = []
    for x_val, y_val in pts:
        mirrored.append([2.0 * rect_x_min - x_val, y_val])
        mirrored.append([2.0 * rect_x_max - x_val, y_val])
        mirrored.append([x_val, 2.0 * rect_y_min - y_val])
        mirrored.append([x_val, 2.0 * rect_y_max - y_val])

    all_points = np.vstack([pts, np.asarray(mirrored, dtype=np.float64)])
    vor = Voronoi(all_points)
    return vor, (rect_x_min, rect_x_max, rect_y_min, rect_y_max)


def compute_vulnerability_map(
    players_2d: np.ndarray | list[list[float]],
    ball_2d: tuple[float, float] | np.ndarray,
    pitch_shape: tuple[int, int] | tuple[int, int, int],
    defending_side: str = "left",
    grid_step: int = 5,
    goal_decay: float = 500.0,
    ball_decay: float = 600.0,
    margin: float = 100.0,
) -> dict[str, Any]:
    """Score defensive space vulnerability using KDTree free space x goal weight x ball weight.

    Vulnerability score at each pitch grid cell ``p``:
        score(p) = d_nearest_defender(p) * 1/(1 + (d_goal(p)/goal_decay)^2)
                                         * 1/(1 + (d_ball(p)/ball_decay)^2)
    """
    side = defending_side.lower()
    if side not in ("left", "right"):
        raise ValueError("defending_side must be 'left' or 'right'.")

    pts = np.asarray(players_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("At least 3 2D player positions are required.")

    ball = np.asarray(ball_2d, dtype=np.float64).reshape(2)
    height, width = int(pitch_shape[0]), int(pitch_shape[1])

    rect_x_min = max(0.0, float(np.min(pts[:, 0])) - margin)
    rect_x_max = min(float(width), float(np.max(pts[:, 0])) + margin)
    rect_y_min = max(0.0, float(np.min(pts[:, 1])) - margin)
    rect_y_max = min(float(height), float(np.max(pts[:, 1])) + margin)

    goal_center = np.array([0.0, height / 2.0]) if side == "left" else np.array([float(width), height / 2.0])

    grid_x, grid_y = np.mgrid[rect_x_min:rect_x_max:grid_step, rect_y_min:rect_y_max:grid_step]
    grid_points = np.c_[grid_x.ravel(), grid_y.ravel()]

    tree = KDTree(pts)
    free_space, _ = tree.query(grid_points)

    dist_goal = np.linalg.norm(grid_points - goal_center, axis=1)
    dist_ball = np.linalg.norm(grid_points - ball, axis=1)

    goal_weight = 1.0 / (1.0 + (dist_goal / goal_decay) ** 2)
    ball_weight = 1.0 / (1.0 + (dist_ball / ball_decay) ** 2)

    scores = free_space * goal_weight * ball_weight
    idx_max = int(np.argmax(scores))
    most_vulnerable_point = grid_points[idx_max]

    defender_dists = np.linalg.norm(pts - most_vulnerable_point, axis=1)
    most_exposed_idx = int(np.argmin(defender_dists))

    return {
        "most_vulnerable_point": [float(most_vulnerable_point[0]), float(most_vulnerable_point[1])],
        "most_exposed_defender_idx": most_exposed_idx,
        "max_score": float(scores[idx_max]),
        "goal_center": [float(goal_center[0]), float(goal_center[1])],
        "bounds": (rect_x_min, rect_x_max, rect_y_min, rect_y_max),
    }


def _draw_tactical_line(
    image: np.ndarray,
    line_points: list[dict[str, float]],
    color_bgr: tuple[int, int, int],
) -> None:
    if len(line_points) <= 1:
        return
    ordered = sorted(line_points, key=lambda p: p["y"])
    for idx in range(len(ordered) - 1):
        p1 = (int(ordered[idx]["x"]), int(ordered[idx]["y"]))
        p2 = (int(ordered[idx + 1]["x"]), int(ordered[idx + 1]["y"]))
        cv2.line(image, p1, p2, color_bgr, 3)


def render_tactical_voronoi(
    pitch_bgr: np.ndarray,
    players_2d: np.ndarray | list[list[float]],
    ball_2d: tuple[float, float] | np.ndarray,
    defending_side: str = "left",
    output_path: str | Path | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Render defensive formation lines, bounded Voronoi cells, and critical vulnerability zone."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    side = defending_side.lower()
    pts = np.asarray(players_2d, dtype=np.float64)
    ball = np.asarray(ball_2d, dtype=np.float64).reshape(2)
    height, width = pitch_bgr.shape[:2]

    formation_info = classify_defensive_lines(pts, defending_side=side)
    vor, _ = compute_bounded_voronoi(pts, (height, width))
    vuln_info = compute_vulnerability_map(pts, ball, (height, width), defending_side=side)

    board = pitch_bgr.copy()
    _draw_tactical_line(board, formation_info["defenders"], (0, 220, 255))
    _draw_tactical_line(board, formation_info["midfielders"], (255, 220, 0))
    _draw_tactical_line(board, formation_info["forwards"], (255, 0, 220))

    label = f"Formation: {formation_info['formation']}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(label, font, 1.1, 3)
    pos_x, pos_y = width - tw - 30, height - 30
    cv2.putText(board, label, (pos_x + 2, pos_y + 2), font, 1.1, (0, 0, 0), 5)
    cv2.putText(board, label, (pos_x, pos_y), font, 1.1, (255, 255, 255), 3)

    board_rgb = cv2.cvtColor(board, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(board_rgb)

    vuln_idx = vuln_info["most_exposed_defender_idx"]
    for i in range(len(pts)):
        region_idx = vor.point_region[i]
        vertices_idx = vor.regions[region_idx]
        if -1 not in vertices_idx and len(vertices_idx) > 0:
            poly = vor.vertices[vertices_idx]
            if i == vuln_idx:
                patch = Polygon(
                    poly,
                    facecolor="#FFC107",
                    edgecolor="white",
                    alpha=0.55,
                    linewidth=2.2,
                    zorder=2,
                    label="Critical Vulnerability Zone (Space + Goal + Ball)",
                )
            else:
                patch = Polygon(
                    poly,
                    facecolor="none",
                    edgecolor="white",
                    alpha=0.72,
                    linewidth=1.4,
                    zorder=2,
                )
            ax.add_patch(patch)

    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        c="#D93025",
        edgecolors="white",
        linewidths=1.4,
        s=110,
        zorder=5,
        label="Defenders",
    )
    ax.plot(
        ball[0],
        ball[1],
        marker="o",
        color="white",
        markeredgecolor="black",
        markersize=12,
        zorder=6,
        label="Ball",
    )
    mvp = vuln_info["most_vulnerable_point"]
    ax.scatter(
        [mvp[0]],
        [mvp[1]],
        marker="X",
        c="#111111",
        edgecolors="#FFC107",
        s=130,
        linewidths=1.2,
        zorder=7,
        label="Peak Vulnerability Point",
    )

    goal_xy = tuple(vuln_info["goal_center"])
    text_xy = (width * 0.04, height * 0.45) if side == "left" else (width * 0.80, height * 0.45)
    ax.annotate(
        "DEFENDED GOAL",
        xy=goal_xy,
        xytext=text_xy,
        arrowprops=dict(facecolor="black", shrink=0.05, width=1.5, headwidth=7),
        fontsize=10,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        zorder=6,
    )

    ax.set_title(
        f"Defensive Voronoi Pitch Control & Vulnerability ({formation_info['formation']})",
        fontsize=14,
        fontweight="bold",
    )
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.legend(dedup.values(), dedup.keys(), loc="upper right", frameon=True, fontsize=9.5)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    plt.tight_layout()

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight", dpi=200)

    if show:
        plt.show()
    plt.close(fig)

    return {
        "formation": formation_info["formation"],
        "num_defenders": int(len(pts)),
        "defending_side": side,
        "most_vulnerable_point": vuln_info["most_vulnerable_point"],
        "most_exposed_defender_idx": vuln_info["most_exposed_defender_idx"],
        "max_vulnerability_score": round(vuln_info["max_score"], 2),
        "output_path": str(output_path) if output_path is not None else None,
    }
