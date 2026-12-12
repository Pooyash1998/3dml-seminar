"""Open a DUSt3R result in a 3D window, rotate it, press Space to save the view for render_video.py --view."""
import argparse, json, os
import numpy as np
import open3d as o3d

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("--out", required=True, help="where to save the view (json)")
p.add_argument("--size", default="912x960", help="window size; same aspect as the final render")
p.add_argument("--cut-top", type=float, default=90, help="drop points above this height percentile (ceiling)")
args = p.parse_args()
W, H = map(int, args.size.split("x"))

r = np.load(args.npz, allow_pickle=True)
pts, imgs, masks = list(r["pts3d"]), list(r["imgs"]), list(r["masks"])
P = np.concatenate([np.asarray(x)[np.asarray(m)] for x, m in zip(pts, masks)])
C = np.concatenate([np.asarray(x)[np.asarray(m)] for x, m in zip(imgs, masks)])
d = np.linalg.norm(P - np.median(P, 0), axis=1)
P, C = P[d <= np.percentile(d, 99)], C[d <= np.percentile(d, 99)]
Rs, ts = r["poses"][:, :3, :3], r["poses"][:, :3, 3]
up = -Rs[:, :, 1].mean(0); up /= np.linalg.norm(up)
center = (np.percentile(P, 5, 0) + np.percentile(P, 95, 0)) / 2
if args.cut_top is not None:
    ht = (P - center) @ up
    P, C = P[ht <= np.percentile(ht, args.cut_top)], C[ht <= np.percentile(ht, args.cut_top)]

pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
pc.colors = o3d.utility.Vector3dVector(np.clip(C, 0, 1).astype(np.float64))


def save(vis):
    cam = vis.get_view_control().convert_to_pinhole_camera_parameters()
    K = cam.intrinsic
    json.dump({"extrinsic": cam.extrinsic.tolist(), "fx": K.get_focal_length()[0], "fy": K.get_focal_length()[1],
               "width": K.width, "height": K.height}, open(args.out, "w"), indent=1)
    print("saved view to", args.out, flush=True)
    return False


os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window("rotate, then press SPACE to save the view (Q to quit)", width=W, height=H)
vis.add_geometry(pc)
vis.register_key_callback(32, save)
opt = vis.get_render_option()
opt.background_color = np.ones(3)
opt.point_size = 2.5
vc = vis.get_view_control()
side = ts[0] - center; side -= side.dot(up) * up; side /= np.linalg.norm(side)
vc.set_lookat(center); vc.set_front(side * np.cos(0.6) + up * np.sin(0.6)); vc.set_up(up * np.cos(0.6) - side * np.sin(0.6)); vc.set_zoom(0.6)  # up must be perpendicular to front
print("left-drag: rotate  ·  scroll: zoom  ·  ctrl/middle-drag: pan  ·  SPACE: save view  ·  Q: quit", flush=True)
vis.run()
vis.destroy_window()
