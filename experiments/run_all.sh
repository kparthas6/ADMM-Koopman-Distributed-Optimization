#!/usr/bin/env bash
# Every result, figure and video of the README, as produced: the timed runs alone on one core first (timing.py, then
# go1_runs.py), then the rest (closed-loop outcomes do not depend on timing, so they may run side by side, one core
# each), the figures and the README's tables. The kernel boot id is recorded (results/logs/boot_id.txt).
#   ./run_all.sh [timed|rest|videos|figures|all]       (default all; about 17 min on a 4-core Xeon)
set -u
E="$(cd "$(dirname "$0")" && pwd)"; R="$E/../results"; L="$R/logs"; mkdir -p "$L" "$R/videos"
PY="${PYTHON:-python}"
boot() { echo "$1 $(date -u +%FT%TZ) boot_id $(cat /proc/sys/kernel/random/boot_id)" >> "$L/boot_id.txt"; }
step() { local name=$1; shift; echo "START $name $(date +%T)"; if "$@" > "$L/$name.log" 2>&1; then echo "DONE $name $(date +%T)";
         else echo "FAILED $name (see results/logs/$name.log)"; fi; }
phase=${1:-all}
cd "$E"
if [ "$phase" = timed ] || [ "$phase" = all ]; then
  boot "timed start"
  step timing taskset -c 0 "$PY" timing.py
  step go1_runs taskset -c 0 "$PY" go1_runs.py
  boot "timed end"
fi
if [ "$phase" = rest ] || [ "$phase" = all ]; then
  boot "rest start"
  step obstacles taskset -c 0 "$PY" obstacles.py &
  step go1_stress taskset -c 1 "$PY" go1_stress.py &
  step convergence taskset -c 2 "$PY" convergence.py &
  step obstacles_original_feet taskset -c 3 "$PY" obstacles.py --original-feet &
  wait
  step go1_rough "$PY" go1_rough.py --workers 4                # each of these runs four at a time itself
  step limits "$PY" limits.py --workers 4
  step swing_model_predict taskset -c 0 "$PY" swing_model.py predict
  step swing_model_closedloop "$PY" swing_model.py closedloop --workers 4
fi
if [ "$phase" = rest ] || [ "$phase" = videos ] || [ "$phase" = all ]; then
  i=0                                                          # one folder per clip, the cores in turn
  for v in "trot03" "flying" "turn" "headon rows+steer" "headon none" "wall rows+steer" "wall rows" "staggered rows+steer" \
           "sphere rows+steer"; do
    set -- $v
    step "video_${1}_${2:-run}" taskset -c $((i % 4)) "$PY" record_video.py $v --out "$R/videos.tmp.$i" &
    i=$((i + 1))
    while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 2; done
  done
  wait
  "$PY" - "$R" <<'EOF'
import json, os, sys, glob, shutil
R = sys.argv[1]; clips = {}
for d in sorted(glob.glob(os.path.join(R, "videos.tmp.*"))):
    clips.update(json.load(open(os.path.join(d, "clips.json"))))
    for f in glob.glob(os.path.join(d, "*.mp4")):
        shutil.move(f, os.path.join(R, "videos", os.path.basename(f)))
    shutil.rmtree(d)
json.dump(dict(sorted(clips.items())), open(os.path.join(R, "videos", "clips.json"), "w"), indent=1)
EOF
  boot "rest end"
fi
if [ "$phase" = figures ] || [ "$phase" = all ]; then
  step figures "$PY" figures.py
  step tables "$PY" tables.py --update-readme
fi
echo "ALL DONE"
