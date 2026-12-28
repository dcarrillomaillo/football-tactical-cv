"""Command-line entry point for tactical football computer vision analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detection import detect_players_yolo
from .homography import compute_homography_dlt, project_points
from .voronoi import render_tactical_voronoi


def _default_demo_coordinates(width: int, height: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Return a realistic compact 4-4-2 defensive block defending the left goal."""
    rel_players = [
        # Back 4
        (0.24, 0.22),
        (0.22, 0.40),
        (0.22, 0.60),
        (0.24, 0.78),
        # Midfield 4
        (0.39, 0.24),
        (0.37, 0.42),
        (0.37, 0.58),
        (0.39, 0.76),
        # Front 2
        (0.54, 0.41),
        (0.54, 0.59),
    ]
    players = np.array([[rx * width, ry * height] for rx, ry in rel_players], dtype=np.float64)
    ball = (0.31 * width, 0.29 * height)
    return players, ball


def _run_interactive_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Run the interactive 4-point DLT calibration + YOLOv8x-seg + Voronoi workflow."""
    if not args.image:
        raise ValueError("--image is required when running in --mode interactive.")

    img_broadcast = cv2.imread(args.image)
    img_pitch = cv2.imread(args.pitch)
    if img_broadcast is None or img_pitch is None:
        raise FileNotFoundError(f"Could not load image '{args.image}' or pitch template '{args.pitch}'.")

    src_pts: list[list[int]] = []
    dst_pts: list[list[int]] = []
    ball_pt: list[int] | None = None
    defending_team_id: int | None = None

    preview_src = img_broadcast.copy()

    def on_src_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(src_pts) < 4:
            src_pts.append([x, y])
            cv2.circle(preview_src, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(preview_src, f"P{len(src_pts)}", (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("1. Select 4 Reference Points (Broadcast)", preview_src)

    cv2.namedWindow("1. Select 4 Reference Points (Broadcast)", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("1. Select 4 Reference Points (Broadcast)", on_src_click)
    cv2.imshow("1. Select 4 Reference Points (Broadcast)", preview_src)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    preview_dst = img_pitch.copy()

    def on_dst_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(dst_pts) < 4:
            dst_pts.append([x, y])
            cv2.circle(preview_dst, (x, y), 5, (255, 0, 0), -1)
            cv2.putText(preview_dst, f"P{len(dst_pts)}", (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.imshow("2. Select Same 4 Points (2D Pitch)", preview_dst)

    cv2.namedWindow("2. Select Same 4 Points (2D Pitch)", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("2. Select Same 4 Points (2D Pitch)", on_dst_click)
    cv2.imshow("2. Select Same 4 Points (2D Pitch)", preview_dst)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    homography = compute_homography_dlt(src_pts, dst_pts)

    players = detect_players_yolo(
        img_broadcast,
        model_path=args.model,
        conf=args.conf,
        use_otsu=not args.no_otsu,
    )
    if len(players) < 3:
        raise RuntimeError(f"Detected only {len(players)} players; at least 3 are required for Voronoi analysis.")

    team_canvas = img_broadcast.copy()
    palette = [(0, 0, 255), (255, 0, 0)]
    for player in players:
        x1, y1, x2, y2 = player["box"]
        color = palette[player["team_slot"]]
        cv2.rectangle(team_canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(team_canvas, f"T{player['team_slot'] + 1}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def on_team_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal defending_team_id
        if event == cv2.EVENT_LBUTTONDOWN:
            for p in players:
                x1, y1, x2, y2 = p["box"]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    defending_team_id = p["team"]
                    break

    cv2.putText(team_canvas, "Click any player on the DEFENDING team", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.namedWindow("3. Select Defending Team", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("3. Select Defending Team", on_team_click)
    cv2.imshow("3. Select Defending Team", team_canvas)
    while defending_team_id is None:
        cv2.waitKey(10)
    cv2.destroyAllWindows()

    ball_canvas = team_canvas.copy()

    def on_ball_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal ball_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            ball_pt = [x, y]
            marked = ball_canvas.copy()
            cv2.circle(marked, (x, y), 7, (255, 255, 255), -1)
            cv2.circle(marked, (x, y), 9, (0, 0, 0), 2)
            cv2.imshow("4. Click Ball Position & Press ENTER", marked)

    cv2.namedWindow("4. Click Ball Position & Press ENTER", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("4. Click Ball Position & Press ENTER", on_ball_click)
    cv2.imshow("4. Click Ball Position & Press ENTER", ball_canvas)
    while True:
        key = cv2.waitKey(10) & 0xFF
        if key == 13 and ball_pt is not None:
            break
    cv2.destroyAllWindows()

    defending_feet = [p["foot_point"] for p in players if p["team"] == defending_team_id]
    defenders_2d = project_points(defending_feet, homography)
    ball_2d = project_points([ball_pt], homography)[0]

    return render_tactical_voronoi(
        img_pitch,
        defenders_2d,
        ball_2d,
        defending_side=args.side,
        output_path=args.output,
        show=args.show,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tactical football CV pipeline: DLT homography, YOLOv8x-seg, Otsu/K-Means, and Voronoi analysis."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "interactive"),
        default="demo",
        help="Use 'demo' for a headless reproducible pitch analysis or 'interactive' for broadcast GUI calibration.",
    )
    parser.add_argument("--image", default=None, help="Path to broadcast football frame (required for interactive mode).")
    parser.add_argument(
        "--pitch",
        default="assets/pitch_template.png",
        help="Path to 2D pitch template image.",
    )
    parser.add_argument("--model", default="yolov8x-seg.pt", help="Ultralytics YOLOv8 segmentation weights path.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO detection confidence threshold.")
    parser.add_argument("--side", choices=("left", "right"), default="left", help="Goal defended by the analyzed team.")
    parser.add_argument(
        "--output",
        default="docs/results/voronoi_demo_output.png",
        help="Destination path for rendered tactical Voronoi diagram.",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON analysis summary.")
    parser.add_argument("--no-otsu", action="store_true", help="Disable Otsu foreground refinement inside jersey masking.")
    parser.add_argument("--show", action="store_true", help="Display the rendered Matplotlib figure interactively.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "demo":
        pitch_bgr = cv2.imread(args.pitch)
        if pitch_bgr is None:
            raise FileNotFoundError(f"Pitch template not found at '{args.pitch}'.")
        height, width = pitch_bgr.shape[:2]
        players_2d, ball_2d = _default_demo_coordinates(width, height)
        summary = render_tactical_voronoi(
            pitch_bgr,
            players_2d,
            ball_2d,
            defending_side=args.side,
            output_path=args.output,
            show=args.show,
        )
    else:
        summary = _run_interactive_pipeline(args)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
