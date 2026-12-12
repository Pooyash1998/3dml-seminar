"""Animate global alignment: every pairwise prediction starts in its own camera frame and moves by its fitted sigma_e * P_e."""
import argparse, colorsys, subprocess
import numpy as np
import cv2
import moderngl
from scipy.spatial.transform import Rotation, Slerp

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("out")
p.add_argument("--seconds", type=float, default=14)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--size", default="1920x1080")
p.add_argument("--per-edge", type=int, default=6000, help="points per pair")
p.add_argument("--min-conf", type=float, default=3.0)
p.add_argument("--elev", type=float, default=25)
p.add_argument("--fit", type=float, default=1.1)
p.add_argument("--turns", type=float, default=0.35)
p.add_argument("--still", type=float, help="write a PNG at this time fraction")
p.add_argument("--bg", default="dark", choices=["dark", "white"])
p.add_argument("--end-az", type=float, default=0, help="final azimuth in degrees from the mean camera direction")
args = p.parse_args()
W, H = map(int, args.size.split("x"))
rng = np.random.default_rng(0)

d = np.load(args.npz)
use = [e for e, (i, j) in enumerate(d["edges"]) if i < j]  # one direction per pair
E = len(use)
pts, cols, tints, eid = [], [], [], []
for k, e in enumerate(use):
    P = d["pts"][e].reshape(-1, 3)
    C = d["cols"][e].reshape(-1, 3)
    keep = np.flatnonzero(d["conf"][e].reshape(-1) > args.min_conf)
    keep = rng.choice(keep, min(args.per_edge, len(keep)), replace=False)
    pts.append(P[keep]); cols.append(C[keep]); eid.append(np.full(len(keep), k))
    tints.append(colorsys.hsv_to_rgb(k / E, 0.75, 1.0))
P0, RGB, EID = np.concatenate(pts), np.concatenate(cols), np.concatenate(eid)
TINT = np.array(tints)[EID]

# decompose each sigma_e * P_e into scale, rotation, translation
T = d["pw_poses"][use]
scale = np.cbrt(np.linalg.det(T[:, :3, :3]))
rots = Rotation.from_matrix(T[:, :3, :3] / scale[:, None, None])
slerps = [Slerp([0, 1], Rotation.concatenate([Rotation.identity(), rots[e]])) for e in range(E)]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def edge_progress(u):  # staggered: pairs fly in one after another
    start = 0.03 + 0.3 * np.arange(E) / max(E - 1, 1)
    return smooth((u - start) / 0.25)


def state(u):
    a = edge_progress(u)
    out = np.empty_like(P0)
    for e in range(E):
        m = EID == e
        R = slerps[e]([a[e]]).as_matrix()[0]
        s = 1 + (scale[e] - 1) * a[e]
        out[m] = s * P0[m] @ R.T + a[e] * T[e, :3, 3]
    col = TINT * (1 - a[EID, None]) * 0.75 + RGB * (0.25 + 0.75 * a[EID, None])
    size = PSIZE_LOCAL[EID] * (1 + (scale[EID] - 1) * a[EID])  # constant on-screen size while each pair rescales
    return out.astype("f4"), col.astype("f4"), size.astype("f4")


# camera zooms from the unaligned blob to the aligned scene
PSIZE_LOCAL = np.ones(E)
final = state(1.0)[0]
c_end, c_start = np.median(final, 0), np.median(P0, 0)
fit_r = lambda X, c: args.fit * np.percentile(np.linalg.norm(X - c, axis=1), 90) / np.sin(np.deg2rad(25))
r_end, r_start = fit_r(final, c_end), fit_r(P0, c_start)
PSIZE_LOCAL = r_end * 0.0035 / scale  # world size at the end = r_end * 0.0035 for every pair
poses = d["poses"]
up = -poses[:, :3, 1].mean(0); up /= np.linalg.norm(up)
ax = poses[:, :3, 3].mean(0) - c_end; ax -= ax.dot(up) * up; ax /= np.linalg.norm(ax)  # side the photos were taken from
bx = np.cross(up, ax)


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


ctx = moderngl.create_standalone_context(require=330)
ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
prog = ctx.program(vertex_shader="""
#version 330
uniform mat4 mvp; uniform float k;
in vec3 in_pos; in vec3 in_col; in float in_size; out vec3 col;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); gl_PointSize = clamp(k * in_size / gl_Position.w, 1.0, 30.0); col = in_col; }
""", fragment_shader="""
#version 330
in vec3 col; out vec4 frag;
void main() { vec2 c = gl_PointCoord * 2.0 - 1.0; if (dot(c, c) > 1.0) discard; frag = vec4(col, 1.0); }
""")
vbo = ctx.buffer(reserve=len(P0) * 7 * 4)
vao = ctx.vertex_array(prog, [(vbo, "3f 3f 1f", "in_pos", "in_col", "in_size")])
samples = min(8, ctx.max_samples)
msfbo = ctx.framebuffer(ctx.renderbuffer((W, H), 4, samples=samples), ctx.depth_renderbuffer((W, H), samples=samples))
fbo = ctx.framebuffer(ctx.renderbuffer((W, H), 4))
FOV = 50


def render(u):
    Pu, Cu, Su = state(u)
    vbo.write(np.hstack([Pu, Cu, Su[:, None]]).astype("f4").tobytes())
    g = smooth((u - 0.03) / 0.5)
    center = c_start + (c_end - c_start) * g
    radius = np.exp(np.log(r_start) + (np.log(r_end) - np.log(r_start)) * g)
    th = np.deg2rad(args.end_az) - 2 * np.pi * args.turns * (1 - u)  # orbit ends facing the captured side
    e = np.deg2rad(args.elev)
    eye = center + radius * np.cos(e) * (np.cos(th) * ax + np.sin(th) * bx) + radius * np.sin(e) * up
    mvp = (perspective(FOV, W / H, radius * 0.01, radius * 20) @ look_at(eye, center, up)).T.astype("f4")
    msfbo.use(); ctx.clear(*((0.07, 0.075, 0.09) if args.bg == "dark" else (1, 1, 1)), 1.0)
    prog["mvp"].write(mvp.tobytes())
    prog["k"].value = H / (2 * np.tan(np.deg2rad(FOV) / 2))
    vao.render(moderngl.POINTS)
    ctx.copy_framebuffer(fbo, msfbo)
    return np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1]


if args.still is not None:
    cv2.imwrite(args.out, cv2.cvtColor(render(args.still), cv2.COLOR_RGB2BGR))
else:
    n = int(args.seconds * args.fps)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    for k in range(n):
        ff.stdin.write(render(k / (n - 1)).tobytes())
    ff.stdin.close(); ff.wait()
print("wrote", args.out, f"{E} pairs, {len(P0):,} points")
