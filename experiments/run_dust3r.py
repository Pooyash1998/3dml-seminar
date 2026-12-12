"""Run DUSt3R + global alignment on a set of images; save glb files and raw results."""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r"))
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.demo import get_3D_model_from_scene

# checkpoint stores its training args as a Namespace; allow it without disabling weights_only
torch.serialization.add_safe_globals([argparse.Namespace])

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth")

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--device", default="mps")
p.add_argument("--graph", default="complete", help="complete | swin-K | oneref-0")
p.add_argument("--niter", type=int, default=300)
p.add_argument("--min-conf", type=float, default=3.0)
p.add_argument("--glb", default="pc", choices=["none", "pc", "both"])
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

t0 = time.time()
model = AsymmetricCroCo3DStereo.from_pretrained(CKPT).to(args.device)
images = load_images(args.images, size=512)
pairs = make_pairs(images, scene_graph=args.graph, prefilter=None, symmetrize=True)
t1 = time.time()
output = inference(pairs, model, args.device, batch_size=1)
t2 = time.time()

mode = GlobalAlignerMode.PointCloudOptimizer if len(images) > 2 else GlobalAlignerMode.PairViewer
scene = global_aligner(output, device=args.device, mode=mode)
if mode == GlobalAlignerMode.PointCloudOptimizer:
    scene.compute_global_alignment(init="mst", niter=args.niter, schedule="cosine", lr=0.01)
t3 = time.time()

def stack(xs):
    xs = [x.detach().cpu().numpy() if torch.is_tensor(x) else x for x in xs]
    if len({x.shape for x in xs}) == 1:
        return np.stack(xs)
    out = np.empty(len(xs), object)  # mixed portrait/landscape views
    for i, x in enumerate(xs):
        out[i] = x
    return out


raw_conf = stack(scene.im_conf)
if mode == GlobalAlignerMode.PointCloudOptimizer:
    scene = scene.clean_pointcloud()  # zero out conf of points hidden behind other views' depth
exports = {"none": [], "pc": [(True, "pointcloud.glb")], "both": [(True, "pointcloud.glb"), (False, "mesh.glb")]}[args.glb]
for as_pc, name in exports:
    f = get_3D_model_from_scene(args.out, True, scene, min_conf_thr=args.min_conf, as_pointcloud=as_pc, cam_size=0.05)
    os.replace(f, os.path.join(args.out, name))
scene.min_conf_thr = float(scene.conf_trf(torch.tensor(args.min_conf)))

np.savez_compressed(
    os.path.join(args.out, "result.npz"),
    imgs=stack(scene.imgs),
    pts3d=stack(scene.get_pts3d()),
    conf=raw_conf,
    conf_clean=stack(scene.im_conf),
    masks=stack(scene.get_masks()),
    poses=scene.get_im_poses().detach().cpu().numpy(),
    focals=scene.get_focals().detach().cpu().numpy(),
    files=np.array(args.images),
)
print(f"{len(images)} images, {len(pairs)} pairs | inference {t2 - t1:.1f}s | alignment {t3 - t2:.1f}s | total {time.time() - t0:.1f}s")
