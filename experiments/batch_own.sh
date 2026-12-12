#!/bin/zsh
# Process all own captures in ME/: photo sets first, then videos in priority order.
cd "$(dirname "$0")"
source env.sh
PY=(.venv/bin/python -I)
LOG=outputs/own/batch.log
mkdir -p outputs/own photos/own

run() {  # name graph images...
  local name=$1 graph=$2; shift 2
  local out=outputs/own/$name
  mkdir -p $out
  local res=$($PY run_dust3r.py "$@" --graph $graph --niter 300 --out $out 2>$out/log.txt | grep "images,")
  echo "$name | $graph | ${res:-FAILED (see $out/log.txt)}" >> $LOG
}

P=photos/own-photos
run photos-open complete $P/IMG_155{3,4,5,6,7,8}.jpg
run photos-closed complete $P/IMG_1559.jpg $P/IMG_156{0,1,2}.jpg
run photos-all complete $P/*.jpg

for spec in 1549:room-open-land:swin-6 1548:room-closed-land:swin-6 1544:table-chair-land:swin-6 \
            1542:chair-land:swin-6 1545:table-land:swin-6 1547:room-closed-land2:swin-6 \
            1541:chair-port-long:swin-6 1543:table-chair-port:swin-6 1546:table-port:swin-6 \
            1539:chair-port-a:swin-6 1540:chair-port-b:swin-6 1550:room-open-port:swin-6 \
            1551:corridor-port:swin-6-noncyclic 1552:openoffice-port:swin-6-noncyclic; do
  id=${spec%%:*}; rest=${spec#*:}; name=${id}_${rest%%:*}; graph=${rest#*:}
  v=ME/IMG_$id.MOV
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $v)
  step=$(python3 -c "print(round($dur / 26, 3))")
  rm -rf photos/own/$name
  $PY extract_frames.py $v --start 0 --end $dur --step $step --out photos/own/$name > /dev/null
  run $name $graph photos/own/$name/*.jpg
done
echo "ALL DONE" >> $LOG
