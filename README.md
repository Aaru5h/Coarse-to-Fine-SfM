# Phone video to 3D: classical, learned and hybrid

Turns a short phone video into a 3D point cloud in three ways, scores them against each other or
against ground truth, and shows them in an interactive web viewer.

| Method | How it finds cameras and points | Hardware |
|---|---|---|
| **COLMAP** (classical) | Matches features, adds one image at a time, bundle adjusts | CPU |
| **VGGT** (learned) | A pretrained transformer, one forward pass; used as released, **not trained here** | NVIDIA GPU |
| **Hybrid** (this project) | VGGT's cameras as the starting point, then SIFT triangulation and coarse-to-fine bundle adjustment | GPU + CPU |

## The hybrid method

1. Run VGGT to get a starting pose for every image and an estimate of the focal length.
2. Match SIFT features between all image pairs.
3. Triangulate the matches using those poses, then bundle adjust with a soft-L1 loss.
4. Repeat, tightening the allowed reprojection error: **64, 32, 16, 8, 4, 4 px**.

**Why coarse to fine:** with COLMAP's default 4 px from the first round, starting poses a few degrees
off lose most of their matches, and the result can be worse than the starting point.

A controlled test on the kitchen photos, using COLMAP's own poses with random noise added as the
starting point (a stand-in for a learned model, **not** VGGT), scored against those original poses.
Both sides use the same feature matches, so this shows that the method recovers, not how accurate it is:

| Starting error (position, rotation) | Two rounds at 4 px | Coarse to fine |
|---|---|---|
| about 4 %, 3° | worse than the start (16 %, 6°) | 0.19 %, 0.05° |

With noise of up to 8° and 10 % of the path radius, and with a focal length wrong by about 15 %,
the final version returned to within 0.13 % and 0.05°.

## Contents

- [The hybrid method](#the-hybrid-method)
- [Results](#results)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Usage](#usage)
- [Parameters](#parameters)
- [Metrics](#metrics)
- [Output files](#output-files)
- [Web viewer](#web-viewer)
- [Design decisions](#design-decisions)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Licences and credits](#licences-and-credits)

## Results

### Against ground truth: ETH3D `pipes`

Photos shrunk to 1600 px wide, run on Google Colab (Tesla T4). Position error is a percentage of the
camera path radius; rotation error is the median angle.

| Images | Method | Posed | Position error (%) | Rotation error (°) | Time (s) |
|---|---|---|---|---|---|
| 14 | COLMAP | 11 | 0.57 | 0.32 | 57.2 |
| 14 | VGGT | 14 | 2.50 | 0.91 | 6.8 |
| 14 | **Hybrid** | **14** | **0.52** | **0.31** | 63.6 |
| 10 | COLMAP | 5 | 9.10 | 60.45 | 33.6 |
| 10 | VGGT | 10 | 3.35 | 1.31 | 3.3 |
| 10 | **Hybrid** | **10** | **0.76** | **0.98** | 39.2 |
| 7 | COLMAP | 5 | 0.75 | 0.49 | 22.6 |
| 7 | VGGT | 7 | 4.28 | 2.60 | 2.2 |
| 7 | **Hybrid** | **7** | **0.92** | **0.46** | 24.2 |
| 5 | COLMAP | 0 | failed | failed | |
| 5 | VGGT | 5 | 6.14 | 11.59 | 1.6 |
| 5 | **Hybrid** | **5** | **3.95** | **2.56** | 17.5 |

- The hybrid had **lower error than VGGT on both measures at every image count**.
- It posed **every image**, where default COLMAP dropped some or failed.
- At 7 images COLMAP's position error is lower than the hybrid's, but it is scored on only the 5
  images it posed.
- The cost is **time**: the hybrid is roughly 9 to 12 times slower than VGGT alone.

This is one scene and one run per setting, so treat it as a first finding, not a general claim.
Scores on 5 cameras are especially noisy. COLMAP ran with default settings and was not tuned.

### On a second scene without ground truth

VGGT's 25 example kitchen photos, measured against COLMAP on the 24 images it posed:

| Method | Posed | Position difference (%) | Rotation difference (°) |
|---|---|---|---|
| VGGT | 25 / 25 | 1.07 | 0.50 |
| Hybrid | 25 / 25 | 0.12 | 0.06 |

The hybrid and COLMAP use the same feature matches, so their closeness is expected and is not
evidence of accuracy.

## How it works

```
video ──ffmpeg──▶ frames ──┬──▶ COLMAP ──▶ poses + sparse points ──┐
                           │                                       ├──▶ compare ──▶ web/data ──▶ viewer
                           └──▶ VGGT ────▶ poses + dense points ───┘
```

### 1. Frame extraction

`ffmpeg` samples frames evenly across the whole video and shrinks anything wider than 1600 px.

### 2. COLMAP (through `pycolmap`)

1. **Feature extraction:** SIFT keypoints in every image.
2. **Exhaustive matching:** every image is compared with every other one, then matches are checked
   geometrically.
3. **Incremental mapping:** start from a good image pair, add one image at a time, triangulate
   points, and refine everything with bundle adjustment.

If COLMAP produces several disconnected models, the one with the most posed images is kept.
`pycolmap` defaults are used for all three stages.

### 3. VGGT

1. Images are resized to 518 px wide (VGGT's default `crop` preprocessing, which centre-crops
   tall images).
2. All images go through the model together in one forward pass.
3. Camera poses are decoded from the model's pose encoding.
4. Points come from its point map. The least confident half is dropped, then up to 100,000 of the
   remaining points are sampled at random with a fixed seed.

### 4. Comparison

Each method invents its own origin, orientation and scale, so the raw outputs cannot be compared.

1. Take the camera centres of the images both methods posed: `C = -Rᵀt`.
2. Find the scale, rotation and shift that best map VGGT's centres onto COLMAP's (**Umeyama**
   least-squares alignment, reflections forbidden).
3. Measure what difference is left (see [Metrics](#metrics)).
4. Apply the same transform to VGGT's points, and express both clouds as seen from COLMAP's first
   camera so the viewer opens looking the way the first photo did.

**Pose convention:** camera-from-world, `x_cam = R · x_world + t`.

## Setup

Needs Python 3.12, and `ffmpeg` for frame extraction (`brew install ffmpeg` on macOS).

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate && pip install -r requirements.txt
```

VGGT needs a CUDA GPU, so it runs on Google Colab through `colab.ipynb`. A Mac cannot run it with
this code.

## Usage

### Record a video

- 20–30 seconds, moving slowly around a still object or scene
- Plenty of texture; avoid blank, shiny or transparent surfaces
- Even lighting, little motion blur
- Move your position, not just the direction you point: 3D needs parallax

### Extract frames

```bash
python recon.py frames video.mp4 frames_mine
```

### Run on Colab

1. Zip the frames. Delete any old zip first, because `zip` adds to an existing one.

   ```bash
   rm -f frames.zip && zip -q -j frames.zip frames_mine/*
   ```

2. Upload `colab.ipynb` to [Google Colab](https://colab.research.google.com) and choose
   **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order, uploading `recon.py` and `frames.zip` when asked. The first run
   downloads about 5 GB of VGGT weights to Colab. The notebook runs all three methods on your
   scene, then the ground-truth stress test.
4. Unzip the downloaded results:

   ```bash
   unzip -o ~/Downloads/results.zip -d web
   ```

### View

```bash
python -m http.server -d web 8000
```

Open <http://localhost:8000>.

### COLMAP only, locally

```bash
python recon.py colmap frames_mine
```

Run `compare` only when the methods were run on the same frames. It reads whatever `.npz` files
are in `web/data/`.

### Test

```bash
python test_recon.py
```

Builds synthetic cameras, moves them into a second coordinate frame with a known scale, rotation
and shift, and asserts that the alignment recovers it and reports zero difference. It also checks
that added noise shows up. It does **not** test COLMAP or VGGT.

## Parameters

### Command line

| Command | Argument | Default | Meaning |
|---|---|---|---|
| `frames` | `video` | required | Input video file |
| | `folder` | required | Where to write the JPEG frames |
| | `--count` | `30` | Number of frames. More gives more overlap but is slower and needs more GPU memory |
| `colmap` | `folder` | required | Folder of `.jpg`, `.jpeg` or `.png` images (at least 3) |
| `vggt` | `folder` | required | Same as above |
| | `--conf-percentile` | `50` | Drops points below this confidence percentile. Higher gives a cleaner, smaller cloud |
| `hybrid` | `folder` | required | Needs `vggt.npz` from a `vggt` run on the same images |
| `compare` | `--gt` | none | Folder holding a ground-truth COLMAP model; without it, COLMAP is the reference |
| `bench` | `folder` | required | Runs all three methods on fewer and fewer images |
| | `--gt` | none | As above. Without it, COLMAP on the largest set is the reference |
| | `--counts` | `25 12 8 5` | Image counts to try, spread evenly over the sequence |
| | `--name` | folder name | Scene name shown in the viewer |

### Fixed in the code

| Setting | Value | Where |
|---|---|---|
| Maximum frame width | 1600 px | `frames()` |
| JPEG quality (`-q:v`) | 2 (high) | `frames()` |
| Maximum points per cloud | 100,000 | `MAX_POINTS` |
| Random seed for point sampling | 0 | `write_ply()`, `vggt()` |
| Hybrid schedule | 64, 32, 16, 8, 4, 4 px | `SCHEDULE` |
| Camera model | one shared camera per run | `match()` |
| VGGT checkpoint | `facebook/VGGT-1B` | `vggt()` |
| VGGT precision | `bfloat16` on compute capability 8.0 and up, otherwise `float16` | `vggt()` |
| Output folder | `web/data/` | `OUT` |

## Metrics

`metrics.json` holds `reference` (`ground truth` or `COLMAP`) and one entry per method:

| Key | Meaning |
|---|---|
| `seconds` | COLMAP: features, matching and mapping. VGGT: the forward pass only. Hybrid: VGGT plus its own matching and refinement |
| `images_used` / `images_total` | Images that received a camera pose / images given |
| `points` | Points kept in the saved cloud |
| `device` | Hardware used |
| `shared_images` | Images posed by both this method and the reference (at least 3) |
| `position_difference_pct` | RMS distance between aligned camera centres, as a percentage of the largest distance from the reference's mean camera centre to any of its cameras |
| `rotation_difference_deg` | Median angle between the two orientations of each camera, after alignment |

`bench.json` holds the scene name, the reference, and one row per image count and method.

## Output files

| File | Contents |
|---|---|
| `web/data/<method>.npz` | Image names, rotations `R` (N×3×3), translations `t` (N×3), points `xyz`, colours `rgb`. Not committed, and not included in the Colab download |
| `web/data/<method>.ply` | Binary point cloud: `x y z red green blue` |
| `web/data/<method>.json` | Timing, image counts, point count, device |
| `web/data/metrics.json` | Timing, counts and scores for every method |
| `web/data/bench.json` | Stress-test table |

`<method>` is `colmap`, `vggt` or `hybrid`.

## Web viewer

`web/index.html` is one static page with no build step and no server code.

- One 3D view per method, sharing one camera, so dragging any rotates all
- Results table, plus the stress-test table when `bench.json` exists
- Centred on the median of COLMAP's points, so a few stray points do not shrink the scene
- COLMAP and hybrid points are drawn larger than VGGT's because there are far fewer of them
- Uses three.js 0.170.0 from the jsDelivr CDN, so it needs an internet connection

To publish it, serve the `web/` folder with any static host, such as GitHub Pages.

## Project layout

```
recon.py          frames, colmap, vggt, hybrid, compare and bench commands
test_recon.py     self-check for the alignment maths
colab.ipynb       runs the whole pipeline on a Colab GPU
requirements.txt  numpy, pycolmap (PyTorch comes with Colab)
web/index.html    viewer
web/data/         results
```

## Design decisions

| Decision | Why |
|---|---|
| Compare against COLMAP | It is a widely used classical baseline, so the learned method has something meaningful to be measured against |
| Pretrained VGGT, no training | The question is how the two approaches behave on phone video, not how to train a large model |
| Similarity alignment (7 degrees of freedom) | Neither method knows the real-world scale or origin |
| Align using camera centres, not point clouds | Both methods give one pose per image, so the matching pairs are already known |
| Report agreement for phone video, error for ETH3D | Only ETH3D has ground truth |
| Hybrid built on `pycolmap` | Triangulation and bundle adjustment are mature; the work is in how to start them from a learned prediction |
| Static web page | Anyone can open it from a link, with nothing to install or keep running |
| One script | The pipeline is small enough to read top to bottom |

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `CUDA out of memory` asking for about 32 GiB | `bfloat16` on a T4 falls back to a slow attention method. The current `recon.py` uses `float16` there; upload the latest copy |
| `CUDA out of memory` otherwise | Too many images. Use a smaller `--count` |
| `VGGT needs a CUDA GPU here` | Switch the Colab runtime to T4 GPU, then run all cells again |
| `COLMAP could not reconstruct` | Too little overlap or texture. Record again, slower, around something detailed |
| `run python recon.py vggt frames/ first` | The VGGT step failed; read the error above this line |
| Colab has `recon (1).py` | The old file was still there. Use **Runtime → Disconnect and delete runtime** and upload again |
| Viewer says there are no results | `web/data/metrics.json` is missing. Check that you unzipped into `web/` |
| Viewer looks out of date | Hard-reload the page (Cmd+Shift+R) |

## Limitations

- Ground-truth results cover one scene, one run per setting.
- Tested so far on example scenes, not yet on self-recorded video.
- Large photos need a lot of memory for SIFT; keep them near 1600 px wide.
- Timings come from single runs on shared Colab machines.
- The scene must be still; neither method is set up for moving objects.
- Results have no real-world units.

## Roadmap

- [x] Run the hybrid and the ground-truth test with real VGGT output
- [ ] Run on self-recorded scenes, including blank walls and reflective objects
- [ ] More ground-truth scenes
- [ ] Publish the viewer

## Licences and credits

- [VGGT](https://github.com/facebookresearch/vggt) (Meta and University of Oxford). The
  `VGGT-1B` checkpoint used here is **non-commercial**; see VGGT's licence.
- [COLMAP](https://colmap.github.io/) and `pycolmap`.
- [three.js](https://threejs.org/).
- The kitchen test photos come from the VGGT repository's examples.
- [ETH3D](https://www.eth3d.net) (CC BY-NC-SA) provides the ground-truth scene.
- VGGT's repository has its own bundle adjustment option built on learned point tracking; this
  project's hybrid is a separate, smaller approach using SIFT.
