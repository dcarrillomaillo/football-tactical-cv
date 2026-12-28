# Tactical Football Computer Vision Pipeline

Modular computer vision and spatial analytics pipeline that projects broadcast football frames onto a 2D tactical pitch using **DLT 2D homography**, **YOLOv8x-seg** instance detection, **Otsu + HSV** jersey masking, **K-Means** team clustering, and **bounded Voronoi** defensive vulnerability scoring.

## 1. Problem Statement

Single-camera broadcast football footage introduces severe perspective distortion, turf occlusion, and visual ambiguity between outfield players, goalkeepers, and referees. Evaluating defensive compactness and spatial vulnerabilities directly in image pixel space is geometrically invalid.

This pipeline separates perception, projective geometry, and spatial scoring into clean, testable Python modules so broadcast detections can be transformed into consistent 2D tactical pitch representations.

## 2. Pipeline & Architecture

```mermaid
flowchart LR
    A[Broadcast Frame] --> B[4-Point DLT<br/>2D Homography]
    A --> C[YOLOv8x-seg<br/>COCO class 0 only]
    C --> D[HSV Turf Removal +<br/>Otsu Thresholding]
    D --> E[K-Means Team<br/>Clustering]
    B --> F[2D Pitch Foot<br/>Projection]
    E --> F
    F --> G[Defensive Line<br/>Classification]
    G --> H[Bounded Voronoi &<br/>KDTree Vulnerability]
```

Key engineering decisions:

- **Strict class filtering (`detection.py`):** Filters YOLO detections strictly to COCO class `0` (`person`), eliminating false-positive non-player objects.
- **Mask-aware jersey color extraction (`detection.py`):** Intersects YOLOv8x-seg binary instance masks (`results[0].masks`) with non-turf HSV masks, then applies **Otsu thresholding** on saturation to isolate foreground jersey colors before deterministic `KMeans` team clustering (`n_clusters=3` to separate Team A, Team B, and referee/outlier detections).
- **Projective 2D homography (`homography.py`):** Computes the 3×3 transformation via Direct Linear Transform (`cv2.findHomography`), supporting optional RANSAC when more than 4 reference points are provided.
- **Bounded Voronoi & multi-factor vulnerability (`voronoi.py`):** Mirrors defender coordinates across bounding pitch edges to guarantee finite Voronoi polygons, then evaluates every pitch grid cell using a `scipy.spatial.KDTree`:

$$\text{Vulnerability}(p) = d_{\text{nearest defender}}(p) \cdot \frac{1}{1 + \left(\frac{d_{\text{goal}}(p)}{500}\right)^2} \cdot \frac{1}{1 + \left(\frac{d_{\text{ball}}(p)}{600}\right)^2}$$

## 3. Results

### Headless Demo — Defensive Block Voronoi & Peak Vulnerability
Generated directly via `python -m football_tactical_cv.cli --mode demo` on a compact `4-4-2` defensive block defending the left goal:

![Defensive Voronoi pitch control and vulnerability output](docs/results/voronoi_demo_output.png)

### Broadcast-to-2D Tactical Board Example
Example output transforming a broadcast match frame onto the top-down pitch template:

![Broadcast to 2D tactical pitch board example](docs/results/tactical_board_example.png)

## 4. Repository Structure

```text
football-tactical-cv/
├── assets/
│   ├── pitch_template.png            # 2D top-down pitch template (1443×862)
│   └── samples/                      # Broadcast sample frames
├── docs/
│   └── results/                      # Rendered tactical & Voronoi output figures
├── src/
│   └── football_tactical_cv/
│       ├── __init__.py
│       ├── homography.py             # DLT / RANSAC 2D homography & projection
│       ├── detection.py              # YOLOv8x-seg, HSV/Otsu masking & K-Means clustering
│       ├── formation.py              # Longitudinal defensive line classification (e.g. 4-4-2)
│       ├── voronoi.py                # Bounded Voronoi & KDTree vulnerability map + renderer
│       └── cli.py                    # Headless demo & interactive OpenCV calibration CLI
├── tests/
│   └── test_tactical_cv.py           # Unit tests (geometry, masking, clustering, rendering)
├── requirements.txt
├── LICENSE
└── README.md
```

## 5. Quickstart

```bash
git clone https://github.com/dcarrillomaillo/football-tactical-cv.git
cd football-tactical-cv
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests (no GPU or YOLO weights required)
PYTHONPATH=src python -m unittest discover -s tests -v  # PowerShell: $env:PYTHONPATH="src"; python -m unittest discover -s tests -v

# Run headless reproducible Voronoi demo
PYTHONPATH=src python -m football_tactical_cv.cli --mode demo --output docs/results/voronoi_demo_output.png
```

### Interactive Broadcast Mode (requires `ultralytics` and `yolov8x-seg.pt`)

```bash
pip install ultralytics
PYTHONPATH=src python -m football_tactical_cv.cli \
  --mode interactive \
  --image assets/samples/broadcast_sample_2.png \
  --pitch assets/pitch_template.png \
  --model yolov8x-seg.pt \
  --side left \
  --output docs/results/custom_voronoi.png
```

## 6. Limitations & Next Technical Improvements

- **Manual 4-point calibration:** Interactive broadcast mode requires clicking 4 pitch landmarks; replacing this with automated pitch keypoint detection would enable full video-stream processing.
- **Static single-frame scoring:** Vulnerability is computed from Euclidean distance rather than player velocity vectors (time-to-intercept / pitch control models).
- **Fixed HSV turf band:** Extreme stadium shadows or artificial lighting can require adaptive turf calibration beyond the default HSV range.

## Acknowledgments

Refactored and modularized from a university Computer Vision (PSIV) group project originally developed with [@ArnauL14](https://github.com/ArnauL14).
