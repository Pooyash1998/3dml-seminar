"""COCO-class masks (person, chair, ...) with torchvision Mask R-CNN, saved as out/<image name>.png."""
import argparse, os
import numpy as np
import cv2
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--score", type=float, default=0.6)
p.add_argument("--label", default="person", help="COCO class name")
p.add_argument("--largest", action="store_true", help="keep only the largest instance per image")
p.add_argument("--dilate", type=int, default=15)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
model = maskrcnn_resnet50_fpn_v2(weights=weights).eval()
cls = weights.meta["categories"].index(args.label)

for f in args.images:
    img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        r = model([x])[0]
    keep = (r["labels"] == cls) & (r["scores"] > args.score)
    inst = r["masks"][keep, 0] > 0.5
    if args.largest and len(inst) > 1:
        inst = inst[inst.flatten(1).sum(1).argmax()][None]
    m = inst.any(0).numpy() if len(inst) else np.zeros(img.shape[:2], bool)
    if args.dilate:
        m = cv2.dilate(m.astype(np.uint8) * 255, np.ones((args.dilate, args.dilate), np.uint8))
    cv2.imwrite(os.path.join(args.out, os.path.splitext(os.path.basename(f))[0] + ".png"), np.uint8(m > 0) * 255)
    print(os.path.basename(f), f"{(m > 0).mean():.1%} {args.label}")
