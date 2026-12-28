"""Tactical football computer vision and spatial control pipeline."""

from .detection import cluster_teams, detect_players_yolo, extract_jersey_color
from .formation import classify_defensive_lines
from .homography import compute_homography_dlt, project_points
from .voronoi import (
    compute_bounded_voronoi,
    compute_vulnerability_map,
    render_tactical_voronoi,
)

__all__ = [
    "classify_defensive_lines",
    "cluster_teams",
    "compute_bounded_voronoi",
    "compute_homography_dlt",
    "compute_vulnerability_map",
    "detect_players_yolo",
    "extract_jersey_color",
    "project_points",
    "render_tactical_voronoi",
]
