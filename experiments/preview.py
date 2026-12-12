"""Quick look at a DUSt3R result: input images + the point cloud seen from a few orbiting viewpoints."""
import argparse, os
import numpy as np
import cv2

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("out")
p.add_argument("--angles", default="0,-25,25")
p.add_argument("--person-masks", help="dir of PNG masks (same names as the input images) to drop")
args = p.parse_args()

r = np.load(args.npz)
m = r["masks"].copy()
if args.person_masks:
    H, W = m.shape[1:]
    for i, f in enumerate(r["files"]):
        pm = cv2.imread(os.path.join(args.person_masks, os.path.splitext(os.path.basename(str(f)))[0] + ".png"), 0)
        s = max(H, W) / max(pm.shape)  # dust3r: resize long side, then center crop
        pm = cv2.resize(pm, (round(pm.shape[1] * s), round(pm.shape[0] * s)))
        y0, x0 = (pm.shape[0] - H) // 2, (pm.shape[1] - W) // 2
        m[i] &= pm[y0:y0 + H, x0:x0 + W] == 0
m = m.reshape(-1)
pts = r["pts3d"].reshape(-1, 3)[m]
col = (r["imgs"].reshape(-1, 3)[m] * 255).astype(np.uint8)
cam0 = r["poses"][0]


def render(yaw_deg, W=640, H=480):
    # orbit around the scene center, starting from camera 0
    c = np.median(pts, 0)
    R0, t0 = cam0[:3, :3], cam0[:3, 3]
    a = np.deg2rad(yaw_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R = R0 @ Ry
    t = c + (R0 @ Ry @ R0.T) @ (t0 - c)
    X = (pts - t) @ R
    z = X[:, 2]
    ok = z > 1e-3
    f = 0.9 * W
    u = (f * X[ok, 0] / z[ok] + W / 2).astype(int)
    v = (f * X[ok, 1] / z[ok] + H / 2).astype(int)
    keep = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, zz, cc = u[keep], v[keep], z[ok][keep], col[ok][keep]
    order = np.argsort(-zz)
    img = np.full((H, W, 3), 255, np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            img[np.clip(v[order] + dv, 0, H - 1), np.clip(u[order] + du, 0, W - 1)] = cc[order]
    cv2.putText(img, f"{yaw_deg:+d} deg", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


ins = [cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2BGR) for im in r["imgs"][:: max(1, len(r["imgs"]) // 4)][:4]]
ins = [cv2.resize(im, (int(im.shape[1] * 240 / im.shape[0]), 240)) for im in ins]
top = np.hstack(ins)
views = np.hstack([render(int(a)) for a in args.angles.split(",")])
top = cv2.copyMakeBorder(top, 0, 0, 0, max(0, views.shape[1] - top.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))
cv2.imwrite(args.out, np.vstack([top[:, : views.shape[1]], views]))
