#!/bin/zsh
# COLMAP baseline on every DUSt3R input set, then a sparse-view sweep (k evenly spaced views around the scan chair).
cd "$(dirname "$0")"
source env.sh
PY=(.venv/bin/python -I)
O=outputs/colmap
LOG=$O/batch.log
mkdir -p $O; : > $LOG

colmap() {  # name dust3r_dir images...
  local name=$1 dd=$2; shift 2
  $PY colmap_baseline.py "$@" --out $O/$name --dust3r $dd/result.npz > $O/$name.log 2>&1
  echo "$name | colmap $(tail -1 $O/$name.log)" >> $LOG
  [ -f $O/$name/colmap.npz ] && echo "$name | dust3r vs colmap $($PY pose_eval.py $dd/result.npz $O/$name/colmap.npz --out $O/$name/pose_vs_dust3r.json)" >> $LOG
}

for d in photos/own/1*(/); do
  n=${d:t}; [ -f outputs/own/$n/result.npz ] && colmap $n outputs/own/$n $d/*.jpg
done
P=photos/own-photos
colmap photos-closed outputs/own/photos-closed $P/IMG_15{59,60,61,62}.jpg
colmap photos-open outputs/own/photos-open $P/IMG_155{3,4,5,6,7,8}.jpg
colmap photos-all outputs/own/photos-all $P/*.jpg

# sparse-view sweep, reference = COLMAP on all 26 frames (full 377 deg orbit, ~14.5 deg per frame)
REF=$O/1565_scanchair/colmap.npz
frames=(photos/own/1565_scanchair/*.jpg)
for k in 2 3 4 6 8 12; do
  name=sweep_k$k
  idx=($($PY -c "import numpy as np; print(*(np.linspace(0, 24.8, $k, endpoint=False).round().astype(int) + 1))"))
  imgs=(); for i in $idx; do imgs+=(${frames[$i]}); done
  rm -rf outputs/own/$name; mkdir -p outputs/own/$name
  dres=$($PY run_dust3r.py $imgs --graph complete --niter 300 --glb none --out outputs/own/$name 2>outputs/own/$name/log.txt | grep "images,")
  echo "$name | dust3r ${dres:-FAILED} | vs ref $($PY pose_eval.py outputs/own/$name/result.npz $REF --out outputs/own/$name/pose_vs_ref.json)" >> $LOG
  $PY colmap_baseline.py $imgs --out $O/$name > $O/$name.log 2>&1
  creg=$(tail -1 $O/$name.log)
  cref=$([ -f $O/$name/colmap.npz ] && $PY pose_eval.py $O/$name/colmap.npz $REF --out $O/$name/pose_vs_ref.json)
  echo "$name | colmap $creg | vs ref ${cref:-none}" >> $LOG
done
echo "COLMAP DONE" >> $LOG
