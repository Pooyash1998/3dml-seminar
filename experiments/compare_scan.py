"""Align a DUSt3R object reconstruction to a metric depth-sensor scan; report DTU-style accuracy / completeness in cm."""
import argparse, json, os
import numpy as np
import cv2
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

p = argparse.ArgumentParser()
p.add_argument("npz", help="DUSt3R result.npz")
p.add_argument("scan", help="metric scan mesh (glb/obj)")
p.add_argument("--out", required=True)
p.add_argument("--crop", type=float, default=0.75, help="DUSt3R crop radius in units of the camera-to-center distance")
p.add_argument("--max-err", type=float, default=0.03, help="colormap range in meters")
p.add_argument("--object-masks", help="dir of 2D object masks (PNG, same names as the input frames)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
o3d.utility.random.seed(args.seed)
np.random.seed(args.seed)


def cloud(P):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))


def remove_floor(P, up, thresh):
    """Dominant plane with normal near `up`: returns (floor height, mask of points above it, floor normal)."""
    rest = np.arange(len(P))
    for _ in range(4):
        (a, b, c, d), inl = cloud(P[rest]).segment_plane(thresh, 3, 2000)
        n = np.array([a, b, c]) / np.linalg.norm([a, b, c])
        if abs(n @ up) > 0.8:
            n = n * np.sign(n @ up)
            h0 = np.median(P[rest[inl]] @ n)
            return h0, (P @ n) > h0 + 2 * thresh, n
        rest = np.delete(rest, inl)  # a wall: drop it and look again
    raise RuntimeError("no floor plane found")


def pick_cluster(P, eps, near=None, up=None):
    """Largest DBSCAN cluster, or (with `near`) the big cluster horizontally closest to `near`."""
    lab = np.array(cloud(P).cluster_dbscan(eps, 10))
    counts = np.bincount(lab[lab >= 0])
    if near is None:
        return lab == counts.argmax()
    big = np.flatnonzero(counts > 0.1 * counts.max())
    dist = [np.linalg.norm(horiz(P[lab == k].mean(0) - near, up)) for k in big]
    return lab == big[int(np.argmin(dist))]


def horiz(P, up):
    return P - np.outer(P @ up, up)


def rot_between(a, b):
    v, c = np.cross(a, b), a @ b
    if c < -0.999:  # opposite: turn 180 degrees about any axis perpendicular to a
        q = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        q /= np.linalg.norm(q)
        return 2 * np.outer(q, q) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# ---------- DUSt3R side ----------
r = np.load(args.npz, allow_pickle=True)
pts, imgs, masks = list(r["pts3d"]), list(r["imgs"]), list(r["masks"])
poses = r["poses"]
Rs, ts = poses[:, :3, :3], poses[:, :3, 3]
up_d = -Rs[:, :, 1].mean(0); up_d /= np.linalg.norm(up_d)
A = sum(np.eye(3) - np.outer(f, f) for f in Rs[:, :, 2])
b = sum((np.eye(3) - np.outer(f, f)) @ c for f, c in zip(Rs[:, :, 2], ts))
center = np.linalg.lstsq(A, b, rcond=None)[0]
cam_d = np.linalg.norm(ts - center, axis=1).mean()

def load_mask(i):
    """2D object mask of view i, resized like DUSt3R's loader (long side, then center crop)."""
    h, w = masks[i].shape
    m = cv2.imread(os.path.join(args.object_masks, os.path.splitext(os.path.basename(str(r["files"][i])))[0] + ".png"), 0)
    s = max(h, w) / max(m.shape)
    m = cv2.resize(m, (round(m.shape[1] * s), round(m.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    y0, x0 = (m.shape[0] - h) // 2, (m.shape[1] - w) // 2
    return m[y0:y0 + h, x0:x0 + w] > 0


scene_pts = np.concatenate([x[m] for x, m in zip(pts, masks)])
scene_pts = scene_pts[np.linalg.norm(horiz(scene_pts - center, up_d), axis=1) < args.crop * cam_d]  # vertical cylinder
scene_pts = np.asarray(cloud(scene_pts).voxel_down_sample(cam_d * 0.004).points)
floor_d, above, up_d = remove_floor(scene_pts, up_d, cam_d * 0.01)  # floor normal is a better "up" than the cameras
if args.object_masks:  # pointmaps are pixel-aligned: a 2D instance mask selects the object's 3D points directly
    obj = [load_mask(i) for i in range(len(masks))]
    Pd = np.concatenate([x[m & o] for x, m, o in zip(pts, masks, obj)])
    Pd = np.asarray(cloud(Pd).voxel_down_sample(cam_d * 0.004).points)
    Pd = Pd[Pd @ up_d > floor_d + cam_d * 0.02]
    Pd = Pd[pick_cluster(Pd, cam_d * 0.03)]
else:
    obj = [np.ones_like(m) for m in masks]
    Pd = scene_pts[above]
    Pd = Pd[pick_cluster(Pd, cam_d * 0.03, near=center, up=up_d)]

# ---------- scan side (metric, glTF y-up) ----------
mesh = trimesh.load(args.scan, force="mesh")
if hasattr(mesh.visual, "material") and hasattr(mesh.visual.material, "to_simple"):
    mesh.visual.material = mesh.visual.material.to_simple()  # GLB PBR texture -> samplable image
Ps, _ = trimesh.sample.sample_surface(mesh, 400000, seed=args.seed)
up_s = np.array([0.0, 1.0, 0.0])
floor_s, above_s, up_s = remove_floor(Ps, up_s, 0.01)
Ps_obj = Ps[above_s]
Ps_obj = Ps_obj[pick_cluster(Ps_obj, 0.03)]

# ---------- initial similarity: match up axis, floor, height, horizontal centroid ----------
hd = np.percentile(Pd @ up_d - floor_d, 99.5)
hs = np.percentile(Ps_obj @ up_s - floor_s, 99.5)
s0 = hs / hd
R0 = rot_between(up_d, up_s)
cd =horiz(Pd, up_d).mean(0) + floor_d * up_d
cs = horiz(Ps_obj, up_s).mean(0) + floor_s * up_s
rng = np.random.default_rng(args.seed)
src = Pd[rng.choice(len(Pd), min(len(Pd), 30000), replace=False)]
tgt = Ps_obj[rng.choice(len(Ps_obj), min(len(Ps_obj), 30000), replace=False)]
kt = cKDTree(tgt)


def umeyama(X, Y):
    """Similarity (s, R, t) minimizing |s R X + t - Y|."""
    mx, my = X.mean(0), Y.mean(0)
    U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx) / len(X))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = np.trace(np.diag(D) @ S) / (X - mx).var(0).sum()
    return s, U @ S @ Vt, my - s * U @ S @ Vt @ mx


def sym_icp(T, dists, iters):
    """ICP with scale using correspondences in both directions, so shrinking the source is not rewarded."""
    for dmax in dists:
        for _ in range(iters):
            S = src @ T[:3, :3].T + T[:3, 3]
            d1, j1 = kt.query(S, distance_upper_bound=dmax)
            d2, j2 = cKDTree(S).query(tgt, distance_upper_bound=dmax)
            ok1, ok2 = np.isfinite(d1), np.isfinite(d2)
            if ok1.sum() + ok2.sum() < 100:
                return T
            s, R, t = umeyama(np.vstack([src[ok1], src[j2[ok2]]]), np.vstack([tgt[j1[ok1]], tgt[ok2]]))
            T = np.eye(4); T[:3, :3], T[:3, 3] = s * R, t
    return T


def chamfer(T, tau=0.03):
    S = src @ T[:3, :3].T + T[:3, 3]
    return np.minimum(kt.query(S)[0], tau).mean() + np.minimum(cKDTree(S).query(tgt)[0], tau).mean()


cands = []
for yaw in np.deg2rad(np.arange(0, 360, 15)):
    Ry = o3d.geometry.get_rotation_matrix_from_axis_angle(up_s * yaw)
    T = np.eye(4)
    T[:3, :3] = s0 * Ry @ R0
    T[:3, 3] = cs - T[:3, :3] @ cd
    T = sym_icp(T, [0.08, 0.05], 8)
    cands.append((chamfer(T), T))
cands.sort(key=lambda c: c[0])
T = sym_icp(cands[0][1], [0.03, 0.015, 0.008], 15)
scale = np.cbrt(np.linalg.det(T[:3, :3]))
fit_score = chamfer(T)

# ---------- metrics ----------
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
    o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))))
Pd_al = Pd @ T[:3, :3].T + T[:3, 3]
# score accuracy only where the scan has the object (depth sensors miss thin dark parts like a chair base)
h_min = np.percentile(Ps_obj @ up_s - floor_s, 1) - 0.02
Pd_eval = Pd_al[Pd_al @ up_s - floor_s >= h_min]
acc = scene.compute_distance(o3d.core.Tensor(Pd_eval.astype(np.float32))).numpy()
comp = np.asarray(cloud(Ps_obj).compute_point_cloud_distance(cloud(Pd_al)))


def stats(x):
    return {"mean_cm": float(100 * x.mean()), "median_cm": float(100 * np.median(x)), "p90_cm": float(100 * np.percentile(x, 90)),
            "within_1cm": float((x < 0.01).mean()), "within_2cm": float((x < 0.02).mean())}


metrics = {"accuracy": stats(acc), "completeness": stats(comp), "overall_cm": float(50 * (acc.mean() + comp.mean())),
           "chamfer_trunc_m": float(fit_score), "scale": float(scale), "n_dust3r_pts": len(Pd), "n_dust3r_eval_pts": len(Pd_eval), "n_scan_pts": len(Ps_obj),
           "object_height_m": float(hs), "eval_from_height_m": float(h_min)}
json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
print(json.dumps(metrics, indent=2))

# ---------- render inputs: DUSt3R views moved into the scan frame, colored by error ----------
lo_h = floor_s + 0.01
rad = np.percentile(np.linalg.norm(horiz(Ps_obj - cs, up_s), axis=1), 99) * 1.15
new_pts, err_imgs, rgb_imgs, new_masks = [], [], [], []
for x, im, m, o in zip(pts, imgs, masks, obj):
    X = x.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    e = scene.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
    inside = (X @ up_s > lo_h) & (np.linalg.norm(horiz(X - cs, up_s), axis=1) < rad)
    t = np.clip(e / args.max_err, 0, 1)[:, None]  # blue (on the scan) -> white -> red (max_err or more)
    col = np.where(t < 0.5, (1 - 2 * t) * [0.18, 0.44, 0.87] + 2 * t * [0.96, 0.96, 0.96],
                   (2 - 2 * t) * [0.96, 0.96, 0.96] + (2 * t - 1) * [0.88, 0.23, 0.12])
    col[X @ up_s - floor_s < h_min] = 0.4  # not scored (no scan there): grey
    new_pts.append(X.reshape(x.shape)); err_imgs.append(col.reshape(im.shape)); rgb_imgs.append(im)
    new_masks.append(m & o & inside.reshape(m.shape))
Rn = np.einsum("ij,njk->nik", T[:3, :3] / scale, Rs)
poses_n = np.tile(np.eye(4), (len(Rs), 1, 1))
poses_n[:, :3, :3], poses_n[:, :3, 3] = Rn, ts @ T[:3, :3].T + T[:3, 3]
focals = r["focals"]
for name, cols in [("aligned_rgb.npz", rgb_imgs), ("aligned_error.npz", err_imgs)]:
    np.savez_compressed(os.path.join(args.out, name), imgs=np.stack(cols), pts3d=np.stack(new_pts), masks=np.stack(new_masks),
                        poses=poses_n, focals=focals, files=r["files"])
np.savez_compressed(os.path.join(args.out, "debug_aligned.npz"), dust3r=Pd_al.astype("f4"), scan=Ps_obj.astype("f4"), up=up_s, floor=floor_s)
Pv, _, Cv = trimesh.sample.sample_surface(mesh, 1500000, sample_color=True, seed=args.seed)
keepv = (Pv @ up_s > floor_s - 0.02) & (np.linalg.norm(horiz(Pv - cs, up_s), axis=1) < rad * 1.6)
np.savez_compressed(os.path.join(args.out, "scan_points.npz"), P=Pv[keepv].astype("f4"), C=(Cv[keepv, :3] / 255.0).astype("f4"))

# error histogram for the slide
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3.2), dpi=200)
ax.hist(100 * acc, bins=60, range=(0, 100 * args.max_err * 1.5), color="#3b7dd8")
ax.axvline(100 * np.median(acc), color="#e8590c", lw=2, label=f"median {100 * np.median(acc):.1f} cm")
ax.set_xlabel("distance to scanned surface (cm)"); ax.set_ylabel("points"); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(args.out, "error_hist.png"))
