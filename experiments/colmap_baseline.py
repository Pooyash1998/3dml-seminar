"""COLMAP baseline (SIFT, exhaustive matching, incremental SfM) on the same images DUSt3R got; optional pose comparison."""
import argparse, json, os, shutil, time
import numpy as np
import pycolmap

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--dust3r", help="DUSt3R result.npz on the same images: also export COLMAP points in its frame")
args = p.parse_args()

shutil.rmtree(args.out, ignore_errors=True)
os.makedirs(args.out)
root = os.path.commonpath([os.path.abspath(f) for f in args.images])
root = root if os.path.isdir(root) else os.path.dirname(root)
names = [os.path.relpath(os.path.abspath(f), root) for f in args.images]
db = os.path.join(args.out, "database.db")

t = {}
t0 = time.time()
pycolmap.extract_features(db, root, image_names=names, device=pycolmap.Device.cpu)
t["features"] = time.time() - t0
t0 = time.time()
pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
t["matching"] = time.time() - t0
t0 = time.time()
recs = pycolmap.incremental_mapping(db, root, os.path.join(args.out, "sparse"))
t["mapping"] = time.time() - t0
t["total"] = sum(t.values())

res = {"images": len(names), "seconds": {k: round(v, 1) for k, v in t.items()}, "models": len(recs),
       "model_sizes": sorted([r.num_reg_images() for r in recs.values()], reverse=True)}
if not recs:
    res.update(registered=0)
    print(json.dumps(res))
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    raise SystemExit
rec = max(recs.values(), key=lambda r: r.num_reg_images())
res.update(registered=rec.num_reg_images(), points=rec.num_points3D(), reproj_px=round(rec.compute_mean_reprojection_error(), 3))

poses = {}  # basename -> cam2world (OpenCV, same convention as DUSt3R)
for im in rec.images.values():
    if im.has_pose:
        w2c = np.eye(4); w2c[:3] = im.cam_from_world().matrix()
        poses[os.path.basename(im.name)] = np.linalg.inv(w2c)
P = np.array([pt.xyz for pt in rec.points3D.values()])
C = np.array([pt.color for pt in rec.points3D.values()]) / 255


def umeyama(X, Y):  # similarity s, R, t with Y ~ s R X + t
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / Xc.var(0).sum()
    return s, R, my - s * R @ mx


if args.dust3r:  # align camera centers to DUSt3R so both clouds can be rendered with the same camera path
    d = np.load(args.dust3r, allow_pickle=True)
    dpose = {os.path.basename(str(f)): T for f, T in zip(d["files"], d["poses"])}
    common = sorted(set(poses) & set(dpose))
    if len(common) >= 3:
        s, R, tr = umeyama(np.array([poses[n][:3, 3] for n in common]), np.array([dpose[n][:3, 3] for n in common]))
        np.savez(os.path.join(args.out, "points_in_dust3r.npz"), P=(s * P @ R.T + tr).astype("f4"), C=C.astype("f4"))

np.savez(os.path.join(args.out, "colmap.npz"), P=P, C=C, names=list(poses), poses=np.array(list(poses.values())))
json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
print(json.dumps(res))
