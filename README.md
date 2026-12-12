# DUSt3R in practice: a seminar report with my own experiments

Seminar report on **DUSt3R: Geometric 3D Vision Made Easy** (Wang et al., CVPR 2024), written for the 3D Machine Learning seminar at TUM (WS 2026/27). Besides summarizing and critically analyzing the paper, I ran DUSt3R on my own photos and videos of an office and compared it against COLMAP and a depth-sensor scan.

**[Read the report (PDF)](report/main.pdf)**

<p align="center">
  <img src="media/room_dollhouse.gif" width="560" alt="DUSt3R reconstruction of an office room from 26 photos">
</p>

## The idea in one picture

DUSt3R skips the classical chain of keypoint matching, pose estimation and triangulation. A transformer looks at two images and directly regresses a *pointmap* for each, a 3D point per pixel in the frame of the first camera. Cameras, intrinsics and matches are read off the pointmaps afterwards, and a global alignment fuses many pairs into one scene.

<p align="center">
  <img src="media/figures/pipeline.png" width="640" alt="DUSt3R pipeline">
</p>

<p align="center">
  <img src="media/global_alignment.gif" width="560" alt="Global alignment animation: pairwise predictions moving into one frame">
  <br><sub>Global alignment: every pairwise prediction starts in its own camera frame and is moved into a common world frame.</sub>
</p>

## Findings from my own experiments

All runs on a laptop GPU (Apple M4 Pro, MPS), 512 px model `DUSt3R_ViTLarge_BaseDecoder_512_dpt`.

**1. Sparse views: DUSt3R works where COLMAP gives up.** k evenly spaced views around a chair, poses compared to COLMAP's reconstruction from all 26 frames (median relative rotation error).

| k views | COLMAP registered | COLMAP error | DUSt3R error |
|---:|---:|---:|---:|
| 2 | 0 / 2 | n/a | 1.9° |
| 3 | 0 / 3 | n/a | 3.3° |
| 4 | 0 / 4 | n/a | 1.3° |
| 6 | 4 / 6 (split 4 + 2) | 1.0° | 1.7° |
| 8 | 3 / 8 | 0.8° | 2.2° |
| 12 | 12 / 12 | 0.1° | 2.0° |

At 2 views the images were 180° apart and DUSt3R still got 1.9°. But once COLMAP can triangulate, it is an order of magnitude more precise.

**2. Geometry is accurate to about a centimetre.** Compared with a depth-sensor scan of the same chair (aligned with symmetric ICP including scale): median accuracy **0.89 cm**, median completeness **0.57 cm**, stable to ±0.01 cm over 5 evaluation seeds.

**3. It is slow at scale.** 26 views (312 image pairs through the network): about 120 s inference plus 195 s global alignment, roughly **320 s**, against **5 to 7 s** for COLMAP on the same images. Both agree on the poses to about 1°.

**4. Confidence flags pairs that do not belong together.** DUSt3R always outputs some geometry, even for two unrelated photos. A pair without overlap got a median confidence of **1.5** (minimum possible is 1), a related pair got **11.7**.

**5. Intrinsics come for free.** Estimated focal length 377 to 384 px against 385 px from the EXIF data, without ever giving the camera parameters.

## Gallery

| | |
|:---:|:---:|
| <img src="media/colmap_vs_dust3r.gif" width="420"><br><sub>COLMAP sparse points (left) vs DUSt3R dense pointmaps (right)</sub> | <img src="media/chair_error.gif" width="420"><br><sub>Chair coloured by distance to the depth-sensor scan</sub> |
| <img src="media/chair_scan_vs_dust3r.gif" width="420"><br><sub>Depth-sensor scan vs DUSt3R</sub> | <img src="media/ten_photos.gif" width="420"><br><sub>Ten photos to one point cloud</sub> |
| <img src="media/table_orbit.gif" width="420"><br><sub>Table and chairs</sub> | <img src="media/corridor.gif" width="420"><br><sub>Corridor from a walking video</sub> |
| <img src="media/chair_orbit.gif" width="420"><br><sub>Office chair</sub> | <img src="media/figures/conf_maps.png" width="420"><br><sub>Confidence maps: unrelated pair vs related pair</sub> |

<p align="center">
  <img src="media/figures/sift_window.jpg" width="560" alt="SIFT matches on a window scene">
  <br><sub>Where COLMAP fails: in front of a reflective window, SIFT finds 221 matches but only 18 are geometrically consistent.</sub>
</p>

## Repository layout

```
report/              LaTeX source and compiled PDF (CVPR-style template)
media/               GIFs and figures shown above
experiments/         scripts for every experiment in the report
  results/           raw logs and metrics behind the numbers above
  dust3r/            official DUSt3R code (git submodule)
```

The scripts in `experiments/`:

| Script | What it does |
|---|---|
| `run_dust3r.py` | DUSt3R + global alignment on a set of images, saves point clouds and raw results |
| `colmap_baseline.py` | COLMAP (SIFT, exhaustive matching, incremental SfM) on the same images |
| `pose_eval.py` | Relative pose errors between two pose sets (RRA@15, RTA@15, mAA@30) |
| `compare_scan.py` | Aligns a reconstruction to a depth-sensor scan, reports accuracy and completeness |
| `ga_pairs.py`, `render_ga.py` | Dump pairwise predictions and animate the global alignment |
| `render_video.py`, `pick_view.py`, `preview.py` | Render and inspect results |
| `extract_frames.py`, `coco_masks.py` | Pick sharp video frames, mask objects |
| `demo_live.py` | Live demo: newest photos from a folder straight into an interactive 3D view |
| `batch_*.sh` | The batch runs behind the report |

## Reproducing

```bash
git clone --recursive https://github.com/Pooyash1998/3dml-seminar
cd 3dml-seminar/experiments
source env.sh                     # keeps uv, Python and all caches inside experiments/
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p dust3r/checkpoints
curl -L -o dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth \
  https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
.venv/bin/python run_dust3r.py path/to/images/*.jpg --out outputs/my_scene
```

The raw photos, videos and depth scans are not included (size and privacy), so the batch scripts will not run as-is. They show the exact settings used.

## Credits

- Paper: Wang, Leroy, Cabon, Chidlovskii, Revaud. *DUSt3R: Geometric 3D Vision Made Easy.* CVPR 2024. [arXiv:2312.14132](https://arxiv.org/abs/2312.14132)
- Code and model weights: [naver/dust3r](https://github.com/naver/dust3r), licensed CC BY-NC-SA 4.0 (non-commercial).
- Baseline: [COLMAP](https://colmap.github.io) via pycolmap.

## License

All rights reserved. The report, all photos, videos, renders and GIFs, and my own code are mine and may not be copied or reused without permission. See [LICENSE](LICENSE). The DUSt3R submodule keeps its own CC BY-NC-SA 4.0 license.
