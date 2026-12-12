"""Render a DUSt3R result.npz to MP4: round point splats, smooth camera path, input cameras as frustums."""
import argparse, json, os, subprocess
import numpy as np
import cv2
import moderngl

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("out")
p.add_argument("--mode", default="reveal", choices=["orbit", "reveal", "follow"])
p.add_argument("--seconds", type=float, default=10)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--size", default="1920x1080")
p.add_argument("--bg", default="dark", choices=["dark", "white"])
p.add_argument("--elev", type=float, default=25, help="orbit elevation in degrees")
p.add_argument("--radius", type=float, default=1.0, help="orbit radius relative to the input cameras")
p.add_argument("--fit", type=float, help="instead: orbit radius so the whole cloud fits in view (1.0 = tight)")
p.add_argument("--cut-top", type=float, help="drop points above this height percentile (removes the ceiling)")
p.add_argument("--center", default="auto", choices=["auto", "cloud"], help="cloud: orbit the bounding-box center (rooms)")
p.add_argument("--turns", type=float, default=1.0)
p.add_argument("--pingpong", action="store_true", help="orbit: sweep out and back (seamless loop without a full turn)")
p.add_argument("--az", type=float, default=0, help="orbit start angle in degrees (0 = first input camera)")
p.add_argument("--view", help="json from pick_view.py: render exactly this camera")
p.add_argument("--denoise", type=float, help="drop this percent of points with the largest neighbour distance (flying points)")
p.add_argument("--fov", type=float, default=50)
p.add_argument("--no-cams", action="store_true")
p.add_argument("--cam-scale", type=float, default=1.0, help="frustum size multiplier")
p.add_argument("--line-px", type=float, default=1.0, help="frustum line width in pixels")
p.add_argument("--point-scale", type=float, default=2.2)
p.add_argument("--keep", type=float, default=99.0, help="drop points beyond this distance percentile")
p.add_argument("--person-masks", help="dir of PNG masks to drop (same names as input images)")
p.add_argument("--still", type=float, help="write a single PNG at this time fraction instead of a video")
p.add_argument("--overlay", help="npz with P, C: extra point cloud drawn in the same frame (e.g. a reference scan)")
p.add_argument("--overlay-size", type=float, default=0.004, help="overlay point size in world units")
p.add_argument("--hide-main", action="store_true", help="draw only the overlay (camera path still from the main npz)")
p.add_argument("--conf-thr", type=float, help="mask by raw confidence > this instead of the saved masks")
p.add_argument("--views", help="comma-separated view indices to draw (camera path still uses all views)")
args = p.parse_args()
W, H = map(int, args.size.split("x"))

# ---------- load points ----------
r = np.load(args.npz, allow_pickle=True)  # views may differ in shape (portrait + landscape)
imgs, pts, masks = list(r["imgs"]), list(r["pts3d"]), [m.copy() for m in r["masks"]]
if args.conf_thr is not None:
    masks = [np.asarray(c) > args.conf_thr for c in r["conf"]]
poses, focals = r["poses"], r["focals"].reshape(-1)
N = len(masks)
hw = [m.shape for m in masks]
if args.views:
    shown = {int(v) for v in args.views.split(",")}
    masks = [m if i in shown else np.zeros_like(m) for i, m in enumerate(masks)]
if args.person_masks:
    for i, f in enumerate(r["files"]):
        h, w = hw[i]
        pm = cv2.imread(os.path.join(args.person_masks, os.path.splitext(os.path.basename(str(f)))[0] + ".png"), 0)
        s = max(h, w) / max(pm.shape)
        pm = cv2.resize(pm, (round(pm.shape[1] * s), round(pm.shape[0] * s)))
        y0, x0 = (pm.shape[0] - h) // 2, (pm.shape[1] - w) // 2
        masks[i] &= pm[y0:y0 + h, x0:x0 + w] == 0

# per-point world footprint: depth in its own camera / focal
Rs, ts = poses[:, :3, :3], poses[:, :3, 3]
size = [((pts[i] - ts[i]) @ Rs[i])[..., 2] / focals[i] * args.point_scale for i in range(N)]
P = np.concatenate([pts[i][masks[i]] for i in range(N)])
C = np.concatenate([imgs[i][masks[i]] for i in range(N)])
S = np.concatenate([size[i][masks[i]] for i in range(N)])
d = np.linalg.norm(P - np.median(P, 0), axis=1)
keep = d <= np.percentile(d, args.keep)
P, C, S = P[keep].astype("f4"), C[keep].astype("f4"), S[keep].astype("f4")
print(f"{len(P):,} points from {N} views")

# ---------- scene frame ----------
up = -Rs[:, :, 1].mean(0); up /= np.linalg.norm(up)
fwd = Rs[:, :, 2]
A = sum(np.eye(3) - np.outer(f, f) for f in fwd)
b = sum((np.eye(3) - np.outer(f, f)) @ c for f, c in zip(fwd, ts))
center = np.linalg.lstsq(A, b, rcond=None)[0]
lo, hi = np.percentile(P, 5, 0), np.percentile(P, 95, 0)
if args.center == "cloud":
    center = (lo + hi) / 2
elif np.linalg.cond(A) > 1e3 or np.any(center < lo) or np.any(center > hi):
    center = np.median(P, 0)  # camera axes don't converge: use the cloud center
if args.cut_top is not None:
    ht = (P - center) @ up
    keep = ht <= np.percentile(ht, args.cut_top)
    P, C, S = P[keep], C[keep], S[keep]
    print(f"{len(P):,} points after removing the ceiling")
if args.denoise:
    from scipy.spatial import cKDTree
    nd = cKDTree(P).query(P, k=9, workers=-1)[0][:, 1:].mean(1)
    keep = nd <= np.percentile(nd, 100 - args.denoise)
    P, C, S = P[keep], C[keep], S[keep]
ax = ts[0] - center; ax -= ax.dot(up) * up; ax /= np.linalg.norm(ax)
bx = np.cross(up, ax)
rel = ts - center
radius = np.linalg.norm(rel - np.outer(rel @ up, up), axis=1).mean() * args.radius
if args.fit:
    r90 = np.percentile(np.linalg.norm(P - center, axis=1), 90)
    radius = args.fit * r90 / np.sin(np.deg2rad(args.fov) / 2)
scale = np.linalg.norm(hi - lo)
VIEW = None
if args.view:  # camera picked in pick_view.py (open3d convention: x right, y down, z forward)
    v = json.load(open(args.view)); E = np.array(v["extrinsic"])
    cv = -np.linalg.solve(E[:3, :3], E[:3, 3])
    fv = E[2, :3] / np.linalg.norm(E[2, :3]); uv = -E[1, :3]; uv -= uv.dot(fv) * fv  # re-orthogonalise, open3d can export a skewed rotation
    VIEW = (cv, cv + fv * scale, uv / np.linalg.norm(uv), np.rad2deg(2 * np.arctan(v["height"] / 2 / v["fy"])))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def orbit_view(theta):
    theta += np.deg2rad(args.az)
    e = np.deg2rad(args.elev)
    eye = center + radius * np.cos(e) * (np.cos(theta) * ax + np.sin(theta) * bx) + radius * np.sin(e) * up
    return eye, center, up, args.fov


def cam_view(i):
    fov = np.rad2deg(2 * np.arctan(hw[i][0] / 2 / focals[i]))
    return ts[i], ts[i] + Rs[i][:, 2] * scale * 0.3, -Rs[i][:, 1], fov


def lerp_view(a, b, t):
    return tuple(np.asarray(x) * (1 - t) + np.asarray(y) * t for x, y in zip(a, b))


def view_at(u):  # u in [0, 1]
    if VIEW is not None:
        return VIEW
    if args.mode == "orbit":
        return orbit_view(2 * np.pi * args.turns * ((1 - np.cos(2 * np.pi * u)) / 2 if args.pingpong else u))
    if args.mode == "reveal":  # hold on input view 0, pull out into an orbit
        if u < 0.12:
            return cam_view(0)
        if u < 0.35:
            return lerp_view(cam_view(0), orbit_view(0), smooth((u - 0.12) / 0.23))
        return orbit_view(2 * np.pi * args.turns * smooth((u - 0.35) / 0.65))
    k = u * (N - 1)  # follow: glide along the input cameras, slightly behind them
    i = min(int(k), N - 2)
    eye, tgt, upv, fov = lerp_view(cam_view(i), cam_view(i + 1), smooth(k - i))
    back = (tgt - eye) / np.linalg.norm(tgt - eye)
    return eye - back * scale * 0.08 + upv * scale * 0.03, tgt, upv, fov


def look_at(eye, tgt, upv):
    f = tgt - eye; f /= np.linalg.norm(f)
    s = np.cross(f, upv); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov, aspect, near, far):
    t = 1 / np.tan(np.deg2rad(fov) / 2)
    return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


# ---------- GL ----------
ctx = moderngl.create_standalone_context(require=330)
ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
pts_prog = ctx.program(vertex_shader="""
#version 330
uniform mat4 mvp; uniform float k;
in vec3 in_pos; in vec3 in_col; in float in_size; out vec3 col;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); gl_PointSize = clamp(k * in_size / gl_Position.w, 1.0, 40.0); col = in_col; }
""", fragment_shader="""
#version 330
in vec3 col; out vec4 frag;
void main() { vec2 c = gl_PointCoord * 2.0 - 1.0; if (dot(c, c) > 1.0) discard; frag = vec4(col, 1.0); }
""")
line_prog = ctx.program(vertex_shader="""
#version 330
uniform mat4 mvp; in vec3 in_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
""", geometry_shader="""
#version 330
layout(lines) in; layout(triangle_strip, max_vertices = 4) out;
uniform vec2 vp; uniform float px;  // expand each line to a px-wide quad
void main() {
    vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
    vec2 d = normalize((b.xy / b.w - a.xy / a.w) * vp), n = vec2(-d.y, d.x) * px / vp;
    gl_Position = vec4(a.xy + n * a.w, a.zw); EmitVertex(); gl_Position = vec4(a.xy - n * a.w, a.zw); EmitVertex();
    gl_Position = vec4(b.xy + n * b.w, b.zw); EmitVertex(); gl_Position = vec4(b.xy - n * b.w, b.zw); EmitVertex();
    EndPrimitive();
}
""", fragment_shader="""
#version 330
uniform vec3 color; out vec4 frag;
void main() { frag = vec4(color, 1.0); }
""")
vao = ctx.vertex_array(pts_prog, [(ctx.buffer(np.hstack([P, C, S[:, None]]).astype("f4").tobytes()), "3f 3f 1f", "in_pos", "in_col", "in_size")])

ov_vao = None
if args.overlay:
    o = np.load(args.overlay)
    Po, Co = o["P"].astype("f4"), o["C"].astype("f4")
    So = np.full((len(Po), 1), args.overlay_size, "f4")
    ov_vao = ctx.vertex_array(pts_prog, [(ctx.buffer(np.hstack([Po, Co, So]).tobytes()), "3f 3f 1f", "in_pos", "in_col", "in_size")])

segs = []
if not args.no_cams:
    dz = scale * 0.04 * args.cam_scale
    for i in range(N):
        cx, cy = hw[i][1] / 2 / focals[i] * dz, hw[i][0] / 2 / focals[i] * dz
        corners = [ts[i] + Rs[i] @ np.array([sx * cx, sy * cy, dz]) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        for j in range(4):
            segs += [ts[i], corners[j], corners[j], corners[(j + 1) % 4]]
    for i in range(N - 1):
        segs += [ts[i], ts[i + 1]]
line_vao = ctx.vertex_array(line_prog, [(ctx.buffer(np.array(segs, "f4").tobytes()), "3f", "in_pos")]) if segs else None

samples = min(8, ctx.max_samples)
msfbo = ctx.framebuffer(ctx.renderbuffer((W, H), 4, samples=samples), ctx.depth_renderbuffer((W, H), samples=samples))
fbo = ctx.framebuffer(ctx.renderbuffer((W, H), 4))
bg = (0.07, 0.075, 0.09) if args.bg == "dark" else (1, 1, 1)


def render(u):
    eye, tgt, upv, fov = view_at(u)
    proj = perspective(fov, W / H, scale * 0.002, scale * 20)
    mvp = (proj @ look_at(eye, tgt, upv)).T.astype("f4").tobytes()
    msfbo.use(); ctx.clear(*bg, 1.0)
    pts_prog["mvp"].write(mvp)
    pts_prog["k"].value = H / (2 * np.tan(np.deg2rad(fov) / 2))
    if not args.hide_main:
        vao.render(moderngl.POINTS)
    if ov_vao:
        ov_vao.render(moderngl.POINTS)
    if line_vao and not (args.mode == "reveal" and u < 0.2):  # no frustums while showing the input view
        line_prog["mvp"].write(mvp); line_prog["vp"].value = (W, H); line_prog["px"].value = args.line_px
        line_prog["color"].value = (1.0, 0.55, 0.1) if args.bg == "dark" else (0.91, 0.45, 0.05)
        line_vao.render(moderngl.LINES)
    ctx.copy_framebuffer(fbo, msfbo)
    return np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1]


if args.still is not None:
    cv2.imwrite(args.out, cv2.cvtColor(render(args.still), cv2.COLOR_RGB2BGR))
else:
    n = int(args.seconds * args.fps)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    for k in range(n):
        ff.stdin.write(render(k / (n - 1)).tobytes())
    ff.stdin.close(); ff.wait()
print("wrote", args.out)
