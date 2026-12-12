#!/bin/zsh
# Remaining own captures after the pause: corridor, open office, mixed-orientation photo sets.
cd "$(dirname "$0")"
source env.sh
PY=(.venv/bin/python -I)
LOG=outputs/own/batch.log

run() {  # name graph images...
  local name=$1 graph=$2; shift 2
  local out=outputs/own/$name
  rm -rf $out; mkdir -p $out
  local res=$($PY run_dust3r.py "$@" --graph $graph --niter 300 --out $out 2>$out/log.txt | grep "images,")
  echo "$name | $graph | ${res:-FAILED (see $out/log.txt)}" >> $LOG
}

P=photos/own-photos
run photos-open complete $P/IMG_155{3,4,5,6,7,8}.jpg
run photos-all complete $P/*.jpg

for spec in 1551:corridor-port 1552:openoffice-port; do
  id=${spec%%:*}; name=${id}_${spec#*:}
  v=ME/IMG_$id.MOV
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $v)
  step=$(python3 -c "print(round($dur / 26, 3))")
  rm -rf photos/own/$name
  $PY extract_frames.py $v --start 0 --end $dur --step $step --out photos/own/$name > /dev/null
  run $name swin-6-noncyclic photos/own/$name/*.jpg
done
echo "REST DONE" >> $LOG
