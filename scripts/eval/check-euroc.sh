#!/bin/bash
# EuRoC regression check: one arm over MH_01_easy, V1_02_medium and V2_02_medium (run.sh, app
# pacing, 1 run each, 2 cores), scored with score.py. Prints one line per sequence:
#   <seq> ate_se3=<m> poses=.. resets=.. p95_ms=.. cmp=<identical|differs|noref> out=<run dir>
# cmp compares traj.txt byte for byte with REF's run of the same sequence (a reference arm's
# output directory: REF/<REF_ARM>_<seq>_s0_r1/traj.txt).
#
#   scripts/eval/check-euroc.sh [arm]
# Env: BIN (binary; target/release/kornia-slam), PRESET (configs/euroc-vio.ron), CPUS (0,1),
#      EUROC (/home/edgar/data/euroc), OUT (/home/edgar/data/runs/euroc-check/<arm>-<sha>), REF,
#      REF_ARM (arm), PY (python with evo, for score.py), VOCAB (presets with a vocabulary).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
arm=${1:-vio}
BIN=${BIN:-$repo/target/release/kornia-slam}
PRESET=${PRESET:-$repo/configs/euroc-vio.ron}
EUROC=${EUROC:-/home/edgar/data/euroc}
PY=${PY:-/home/edgar/data/runs/euroc-baseline-2026-12-02/.venv/bin/python}
sha=$(git -C "$repo" rev-parse --short HEAD)
OUT=${OUT:-/home/edgar/data/runs/euroc-check/$arm-$sha}
seqs=(MH_01_easy V1_02_medium V2_02_medium)

PACE=app RUNS=1 JOBS=1 CPUS=${CPUS:-0,1} BIN=$BIN "$here/run.sh" "$arm" "$PRESET" "$OUT" \
  "${seqs[@]/#/$EUROC/}" || echo "check-euroc.sh: run.sh reported failed runs" >&2

for seq in "${seqs[@]}"; do
  d=$OUT/${arm}_${seq}_s0_r1
  ate=$("$PY" -I "$here/score.py" "$d" | "$PY" -I -c \
    'import json,sys; r=json.loads(sys.stdin.read()); print(r.get("traj.txt", {}).get("ate_se3_rmse", "NA"))' \
    || echo NA)
  poses=$(grep -cv '^#' "$d/traj.txt" 2>/dev/null || echo 0)
  resets=$(grep -o '^\[summary\] vio .* resets=[0-9]*' "$d/err.log" 2>/dev/null | grep -o 'resets=[0-9]*' | cut -d= -f2 || true)
  p95=$(grep -o '^\[summary\] vio_ms .*p95=[0-9.]*' "$d/err.log" 2>/dev/null | grep -o 'p95=[0-9.]*' | cut -d= -f2 || true)
  cmp=noref
  if [ -n "${REF:-}" ]; then
    ref=$REF/${REF_ARM:-$arm}_${seq}_s0_r1/traj.txt
    cmp=differs; cmp -s "$ref" "$d/traj.txt" && cmp=identical
  fi
  echo "$seq ate_se3=$ate poses=$poses resets=${resets:-NA} p95_ms=${p95:-NA} cmp=$cmp sha=$sha md5=$(md5sum "$BIN" | cut -c1-8) out=$d"
done | tee "$OUT/result.txt"
