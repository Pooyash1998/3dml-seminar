"""Live demo: newest N photos from a folder (e.g. AirDrop to ~/Downloads) -> DUSt3R -> interactive 3D window."""
import argparse, glob, os, subprocess, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r"))
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

torch.serialization.add_safe_globals([argparse.Namespace])
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth")

p = argparse.ArgumentParser()
p.add_argument("folder", nargs="?", default=os.path.expanduser("~/Downloads"))
p.add_argument("--latest", type=int, default=2, help="use the newest N images in the folder")
p.add_argument("--min-conf", type=float, default=3.0)
p.add_argument("--no-view", action="store_true", help="run without opening the 3D window")
args = p.parse_args()

exts = ("*.jpg", "*.jpeg", "*.png", "*.heic", "*.JPG", "*.JPEG", "*.PNG", "*.HEIC")
files = sorted({f for e in exts for f in glob.glob(os.path.join(args.folder, e))}, key=os.path.getmtime)[-args.latest:]
if len(files) < 2:
    sys.exit(f"need at least 2 images in {args.folder}, found {len(files)}")
tmp = tempfile.mkdtemp()
imgs = []
for f in files:  # HEIC from the iPhone -> JPEG with the built-in sips
    if f.lower().endswith(".heic"):
        out = os.path.join(tmp, os.path.splitext(os.path.basename(f))[0] + ".jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", f, "--out", out], check=True, capture_output=True)
        f = out
    imgs.append(f)
print("images:", [os.path.basename(f) for f in files])

model = AsymmetricCroCo3DStereo.from_pretrained(CKPT).to("mps")
t0 = time.time()
images = load_images(imgs, size=512, verbose=False)
pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
output = inference(pairs, model, "mps", batch_size=1, verbose=False)
mode = GlobalAlignerMode.PointCloudOptimizer if len(images) > 2 else GlobalAlignerMode.PairViewer
scene = global_aligner(output, device="mps", mode=mode, verbose=False)
if mode == GlobalAlignerMode.PointCloudOptimizer:
    scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)
print(f"DUSt3R: {time.time() - t0:.1f} s for {len(images)} images")

pts = [x.detach().cpu().numpy() for x in scene.get_pts3d()]
conf = [c.detach().cpu().numpy() for c in scene.im_conf]
cols = [np.asarray(im) for im in scene.imgs]
P = np.concatenate([p[c > args.min_conf] for p, c in zip(pts, conf)])
C = np.concatenate([col[c > args.min_conf] for col, c in zip(cols, conf)])
print(f"{len(P):,} points, median confidence {np.median(np.concatenate([c.ravel() for c in conf])):.1f}")
if args.no_view:
    sys.exit()

import open3d as o3d
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
pc.colors = o3d.utility.Vector3dVector(C.astype(np.float64))
pc.transform(np.diag([1, -1, -1, 1]))  # OpenCV camera frame -> viewer frame (y up)
vis = o3d.visualization.Visualizer()
vis.create_window("DUSt3R live", 1600, 1000)
vis.add_geometry(pc)
opt = vis.get_render_option()
opt.background_color = np.array([0.07, 0.075, 0.09])
opt.point_size = 2.5
vis.run()
vis.destroy_window()
