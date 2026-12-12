"""Run DUSt3R + global alignment and dump every pairwise prediction with its fitted sigma_e * P_e (for the alignment animation)."""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r"))
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.cloud_opt.commons import edge_str

torch.serialization.add_safe_globals([argparse.Namespace])
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth")

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--device", default="mps")
p.add_argument("--niter", type=int, default=300)
args = p.parse_args()

model = AsymmetricCroCo3DStereo.from_pretrained(CKPT).to(args.device)
images = load_images(args.images, size=512)
pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
output = inference(pairs, model, args.device, batch_size=1)
scene = global_aligner(output, device=args.device, mode=GlobalAlignerMode.PointCloudOptimizer)
scene.compute_global_alignment(init="mst", niter=args.niter, schedule="cosine", lr=0.01)

np_ = lambda x: x.detach().cpu().numpy()
imgs = [np.asarray(im) for im in scene.imgs]
pw = np_(scene.get_pw_poses())  # cam-to-world, scale folded into R and t
edges, pts, cols, confs = [], [], [], []
for e, (i, j) in enumerate(scene.edges):
    s = edge_str(i, j)
    edges.append((i, j))
    pts.append(np.stack([np_(scene.pred_i[s]), np_(scene.pred_j[s])]))
    confs.append(np.stack([np_(scene.conf_i[s]), np_(scene.conf_j[s])]))
    cols.append(np.stack([imgs[i], imgs[j]]))
np.savez_compressed(os.path.join(args.out, "ga_pairs.npz"), edges=np.array(edges), pts=np.array(pts), conf=np.array(confs),
                    cols=np.array(cols), pw_poses=pw, poses=np_(scene.get_im_poses()), files=np.array(args.images))
print(len(edges), "edges", np.array(pts).shape)
