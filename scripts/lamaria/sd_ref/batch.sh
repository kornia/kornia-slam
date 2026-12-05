#!/bin/bash
# SLAM Dunk rebuild on one sequence at full length: seed -> front end -> revisits -> PGO -> BA
# -> densify -> official CP at every image. Appends one summary line to $SD/batch/summary.txt;
# a failed stage writes a FAILED line instead and stops.
#
#   scripts/lamaria/sd_ref/batch.sh <seq> <cpus a,b> [tag]
#
# Required env: SEED (a world_from_imu trajectory at every image, e.g. a check.sh run's traj.txt;
#      result.txt beside it gives the seed_cp column, pgt_imu.txt the revisit diagnostics),
#      LAMARIA_DATA, LAMARIA_EVAL, LAMARIA_PY (as check.sh; LAMARIA_PY also runs pgo.py and ba.py),
#      CV2_PY (a Python with OpenCV for frontend.py and revisit.py). See ../requirements*.txt.
# Optional env: LAMARIA_REPO (ba.py's cvg/lamaria checkout; default LAMARIA_EVAL), KS (the
#      kornia-slam binary for densify), SD (output root, default $repo/target/lamaria-sd).
# Laptop limits: a stage starts only with MemAvailable >= 8 GB (8e9 B), one start per 90 s, at most one
# front end (about 4 GB at 1500 keyframes) and two BA solves at once.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
seq=${1:?usage: batch.sh <seq> <cpus> [tag]}; cpus=${2:?cpus}; tag=${3:-pin}
SEED=${SEED:?set SEED to the seed trajectory}
DATA=${LAMARIA_DATA:?set LAMARIA_DATA to the LaMAria data root}
: "${LAMARIA_EVAL:?set LAMARIA_EVAL to a cvg/lamaria checkout}"
PX=${LAMARIA_PY:?set LAMARIA_PY to the evaluator Python (pycolmap, pyceres)}
PY=${CV2_PY:?set CV2_PY to a Python with OpenCV}
export LAMARIA_REPO=${LAMARIA_REPO:-$LAMARIA_EVAL}
SD=${SD:-$repo/target/lamaria-sd}
KS=${KS:-$repo/target/release/kornia-slam}
LOCKS=$SD/batch/locks; LOG=$SD/batch/logs; mkdir -p "$LOCKS" "$LOG" "$SD"/{front,revisit,pgo,ba,check}
name=$seq-$tag; stages=""

mem_gb() { awk '/MemAvailable/ {printf "%.1f", $2 * 1024 / 1e9}' /proc/meminfo; }

# run <stage> <slots> cmd...: waits for a slot of <stage> and for memory, then runs cmd on $cpus.
run() {
  local stage=$1 slots=$2 fd i; shift 2
  while :; do
    for i in $(seq 1 "$slots"); do
      exec {fd}>"$LOCKS/$stage.$i"
      flock -n "$fd" && break 2
      exec {fd}>&-
    done
    sleep 20
  done
  exec {gate}>"$LOCKS/start"; flock "$gate"
  until awk '/MemAvailable/ {exit !($2 * 1024 >= 8e9)}' /proc/meminfo; do sleep 30; done
  local mem; mem=$(mem_gb); local t0; t0=$(date +%s)
  /usr/bin/time -v -o "$LOG/$name-$stage.time" taskset -c "$cpus" "$@" > "$LOG/$name-$stage.log" 2>&1 &
  local pid=$!
  sleep 90; flock -u "$gate"; exec {gate}>&-
  local rc=0; wait "$pid" || rc=$?
  flock -u "$fd"; exec {fd}>&-
  local rss; rss=$(awk '/Maximum resident/ {printf "%.1f", $6 / 1048576}' "$LOG/$name-$stage.time" 2>/dev/null || echo NA)
  stages+=" $stage=$(( $(date +%s) - t0 ))s/mem${mem}G/rss${rss}G"
  [ "$rc" = 0 ] || { echo "$(date +%F\ %T) $name FAILED stage=$stage rc=$rc$stages" >> "$SD/batch/summary.txt"; exit "$rc"; }
}

field() { grep -o " $1=[^ ]*" "$2" 2>/dev/null | head -1 | cut -d= -f2; }

seed_dir=$(dirname "$SEED")
seed_cp=$(field cp_score "$seed_dir/result.txt" || echo NA)

front=$SD/front/$name
run front 1 "$PY" -I "$here/frontend.py" "$DATA" "$seq" "$SEED" "$front"
pgt=(); [ -s "$seed_dir/pgt_imu.txt" ] && pgt=(--pgt "$seed_dir/pgt_imu.txt")  # diagnostic columns only
run revisit 4 "$PY" -I "$here/revisit.py" "$SEED" "$front" "$SD/revisit/$name" "${pgt[@]}"
rm -f "$front.desc.npz"  # only the revisit verification reads descriptors
run pgo 4 "$PX" -I "$here/pgo.py" "$SEED" "$front" "$SD/revisit/$name" "$SD/pgo/$name.kf.txt"
run ba 2 "$PX" -I "$here/ba.py" "$DATA" "$seq" "$SD/pgo/$name.kf.txt" "$front" "$SD/ba/$name.kf.txt" --edges "$SD/revisit/$name"
run densify 4 "$KS" densify --keyframes "$SD/ba/$name.kf.txt" --frames "$SEED" --out "$SD/ba/$name.txt"
run check 4 env TRAJ="$SD/ba/$name.txt" OUT="$SD/check" CPUS="$cpus" "$here/../check.sh" "$seq" 0 end "sd-$tag"
r=$LOG/$name-check.log
rev=$(grep -o 'tested=[0-9]* verified=[0-9]* verified_ge5m=[0-9]*' "$LOG/$name-revisit.log" | head -1)
echo "$(date +%F\ %T) $name cp=$(field cp_score "$r") seed_cp=$seed_cp cps=$(field cps "$r") along=$(field along_ate "$r")" \
  "vcp=$(field vcp "$r") scale_std=$(field scale_std "$r") frames_without_pose=$(field frames_without_pose "$r") $rev$stages" \
  >> "$SD/batch/summary.txt"
