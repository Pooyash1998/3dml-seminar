"""Relative pose errors between two pose sets (npz with poses + files/names), as in the paper: RRA@15, RTA@15, mAA@30."""
import argparse, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("est", help="npz to evaluate (DUSt3R result.npz or colmap.npz)")
p.add_argument("ref", help="reference npz")
p.add_argument("--out", help="write metrics json here")
args = p.parse_args()


def load(f):
    d = np.load(f, allow_pickle=True)
    names = d["files"] if "files" in d else d["names"]
    return {os.path.basename(str(n)): T for n, T in zip(names, d["poses"])}


est, ref = load(args.est), load(args.ref)
common = sorted(set(est) & set(ref))
rerr, terr = [], []
for i in range(len(common)):
    for j in range(i + 1, len(common)):
        a, b = common[i], common[j]
        Re, Rr = np.linalg.inv(est[b]) @ est[a], np.linalg.inv(ref[b]) @ ref[a]
        rerr.append(np.rad2deg(np.arccos(np.clip((np.trace(Re[:3, :3].T @ Rr[:3, :3]) - 1) / 2, -1, 1))))
        te, tr = Re[:3, 3], Rr[:3, 3]
        terr.append(np.rad2deg(np.arccos(np.clip(te @ tr / np.linalg.norm(te) / np.linalg.norm(tr), -1, 1))))
rerr, terr = np.array(rerr), np.array(terr)
err = np.maximum(rerr, terr)
res = {"common_images": len(common), "ref_images": len(ref), "pairs": len(err)}
if len(err):
    res.update({"rot_err_median_deg": round(float(np.median(rerr)), 2), "trans_err_median_deg": round(float(np.median(terr)), 2),
                "RRA@15": round(float((rerr < 15).mean() * 100), 1), "RTA@15": round(float((terr < 15).mean() * 100), 1),
                "mAA@30": round(float(np.mean([(err < th).mean() for th in range(1, 31)]) * 100), 1)})
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps(res))
