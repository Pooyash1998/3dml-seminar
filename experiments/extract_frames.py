"""Pick the sharpest frame from each time window of a video segment."""
import argparse, os
import cv2

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--start", type=float, required=True, help="seconds")
p.add_argument("--end", type=float, required=True)
p.add_argument("--step", type=float, default=1.5, help="window length in seconds")
p.add_argument("--size", type=int, default=1280, help="long side in pixels")
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
frame_idx, k, best = int(args.start * fps), 0, None
while frame_idx < args.end * fps:
    ok, f = cap.read()
    if not ok:
        break
    t = frame_idx / fps
    w = int((t - args.start) // args.step)
    if w != k and best:
        cv2.imwrite(os.path.join(args.out, f"{k:03d}_t{best[1]:.2f}.jpg"), best[2])
        best = None
    k = w
    sharp = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if best is None or sharp > best[0]:
        s = args.size / max(f.shape[:2])
        best = (sharp, t, cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA))
    frame_idx += 1
if best:
    cv2.imwrite(os.path.join(args.out, f"{k:03d}_t{best[1]:.2f}.jpg"), best[2])
print(len(os.listdir(args.out)), "frames")
