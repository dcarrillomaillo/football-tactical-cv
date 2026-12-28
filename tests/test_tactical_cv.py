"""Unit tests for homography, jersey masking, clustering, formation, and Voronoi scoring."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from football_tactical_cv.detection import cluster_teams, extract_jersey_color  # noqa: E402
from football_tactical_cv.formation import classify_defensive_lines  # noqa: E402
from football_tactical_cv.homography import compute_homography_dlt, project_points  # noqa: E402
from football_tactical_cv.voronoi import (  # noqa: E402
    compute_bounded_voronoi,
    compute_vulnerability_map,
    render_tactical_voronoi,
)


class TestTacticalCV(unittest.TestCase):
    def test_homography_dlt_round_trip(self) -> None:
        src = np.array([[100, 100], [500, 120], [560, 400], [60, 380]], dtype=np.float32)
        dst = np.array([[0, 0], [1000, 0], [1000, 600], [0, 600]], dtype=np.float32)
        h_mat = compute_homography_dlt(src, dst)
        projected = project_points(src, h_mat)
        np.testing.assert_allclose(projected, dst, atol=1e-2)

    def test_homography_rejects_fewer_than_four_points(self) -> None:
        with self.assertRaises(ValueError):
            compute_homography_dlt([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1]])

    def test_extract_jersey_color_ignores_turf_and_respects_mask(self) -> None:
        # Build synthetic crop: green pitch background + red jersey patch in BGR
        crop = np.full((60, 40, 3), (40, 180, 40), dtype=np.uint8)
        crop[15:45, 10:30] = (20, 20, 220)  # Saturated red in BGR
        mask = np.zeros((60, 40), dtype=np.uint8)
        mask[12:48, 8:32] = 1

        dominant = extract_jersey_color(crop, seg_mask=mask, use_otsu=True)
        # Red channel (index 2) must strongly dominate blue (0) and green (1)
        self.assertGreater(dominant[2], 180.0)
        self.assertLess(dominant[1], 60.0)
        self.assertLess(dominant[0], 60.0)

    def test_cluster_teams_separates_two_teams_and_referee(self) -> None:
        colors = (
            [[20, 20, 220]] * 5   # Team A (red)
            + [[220, 30, 20]] * 5 # Team B (blue)
            + [[0, 230, 230]]     # Referee (yellow)
        )
        labels, team_a, team_b = cluster_teams(colors, n_clusters=3, random_state=42)
        self.assertEqual(len(labels), 11)
        self.assertNotEqual(team_a, team_b)
        self.assertEqual(len(set(labels[:5])), 1)
        self.assertEqual(len(set(labels[5:10])), 1)
        self.assertNotIn(labels[10], (team_a, team_b))

    def test_classify_defensive_lines_442_both_directions(self) -> None:
        players_left = [
            [100, 100], [100, 200], [100, 300], [100, 400],  # Back 4
            [250, 110], [250, 210], [250, 310], [250, 410],  # Mid 4
            [400, 200], [400, 320],                          # Front 2
        ]
        res_left = classify_defensive_lines(players_left, defending_side="left")
        self.assertEqual(res_left["formation"], "4-4-2")

        players_right = [[1000 - x, y] for x, y in players_left]
        res_right = classify_defensive_lines(players_right, defending_side="right")
        self.assertEqual(res_right["formation"], "4-4-2")

    def test_voronoi_vulnerability_and_headless_render(self) -> None:
        pitch = np.full((600, 1000, 3), (45, 130, 45), dtype=np.uint8)
        players = np.array(
            [
                [220, 130], [210, 250], [210, 360], [220, 480],
                [380, 140], [370, 260], [370, 350], [380, 470],
                [540, 240], [540, 360],
            ],
            dtype=np.float64,
        )
        ball = (300.0, 180.0)

        vor, bounds = compute_bounded_voronoi(players, pitch.shape)
        self.assertEqual(len(bounds), 4)
        for i in range(len(players)):
            verts = vor.regions[vor.point_region[i]]
            self.assertNotIn(-1, verts)
            self.assertGreater(len(verts), 0)

        vuln = compute_vulnerability_map(players, ball, pitch.shape, defending_side="left")
        self.assertGreater(vuln["max_score"], 0.0)
        self.assertGreaterEqual(vuln["most_exposed_defender_idx"], 0)
        self.assertLess(vuln["most_exposed_defender_idx"], len(players))

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "voronoi_test.png"
            summary = render_tactical_voronoi(
                pitch,
                players,
                ball,
                defending_side="left",
                output_path=out_png,
                show=False,
            )
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 10_000)
            self.assertEqual(summary["formation"], "4-4-2")


if __name__ == "__main__":
    unittest.main()
