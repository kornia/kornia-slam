#!/bin/bash
# One-line LaMAria accuracy check on a time window, scored by the official evaluator.
#
#   scripts/lamaria/check.sh <seq> [start_s end_s|end] [tag]
#
# Runs the release binary on the window (2 cores, unpaced), keeps only the control
# points seen inside the window, and prints:
#   <seq> <start>-<end>s cp_score=.. cps=.. frames_without_pose=.. segments=.. wall=..s
# Env: TRAJ (score this world_from_imu file instead of running), BIN (binary), CONFIG (run-file template; @SEQ@ @DATA@ @START@ @END@ are filled in),
#      LAMARIA_DATA, LAMARIA_EVAL (cvg/lamaria checkout), LAMARIA_PY, CPUS, OUT.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
seq=${1:?usage: check.sh <seq> [start_s end_s|end] [tag]}; start=${2:-0}; end=${3:-end}; tag=${4:-run}
BIN=${BIN:-$repo/target/release/kornia-slam}
CONFIG=${CONFIG:-$here/lamaria-rig.ron.in}
LAMARIA_DATA=${LAMARIA_DATA:-/home/edgar/dev/.flux-connect-scratch/bench/lamaria/data}
LAMARIA_EVAL=${LAMARIA_EVAL:-/home/edgar/dev/.flux-connect-scratch/bench/lamaria/repo}
LAMARIA_PY=${LAMARIA_PY:-/home/edgar/dev/.flux-connect-scratch/bench/lamaria/px/.pixi/envs/default/bin/python}
CPUS=${CPUS:-0,1}
data=$LAMARIA_DATA/$seq; cam0=$data/asl/$seq/aria/cam0/data.csv
sha=$(git -C "$repo" rev-parse --short HEAD); md5=$( [ -n "${TRAJ:-}" ] && echo none || md5sum "$BIN" | cut -c1-8)
out=${OUT:-/home/edgar/data/runs/lamaria-check}/$seq-$start-$end-$tag-$sha; mkdir -p "$out"

end_ron=$([ "$end" = end ] && echo None || echo "Some($end)")
sed -e "s|@SEQ@|$seq|g" -e "s|@DATA@|$LAMARIA_DATA|g" -e "s|@START@|Some($start)|g" -e "s|@END@|$end_ron|g" \
  "$CONFIG" > "$out/run.ron"
echo "bin=$BIN md5=$md5 sha=$sha cpus=$CPUS load=$(cut -d' ' -f1-3 /proc/loadavg)" > "$out/meta.txt"

t0=$(date +%s)
if [ -n "${TRAJ:-}" ]; then  # score an existing world_from_imu trajectory, no run
  cp "$TRAJ" "$out/traj.txt"; echo "traj=$TRAJ" >> "$out/meta.txt"
else
  taskset -c "$CPUS" "$BIN" --config "$out/run.ron" --no-tui --trajectory-out "$out/traj.txt" \
    > "$out/stdout.txt" 2> "$out/stderr.txt" < /dev/null || echo "exit=$?" >> "$out/meta.txt"
fi
wall=$(( $(date +%s) - t0 ))

read -r cps cps_h < <(python3 -I "$here/cpwindow.py" cut "$data/ground_truth/sparse/$seq.json" "$cam0" "$start" "$end" "$out/cp.json")
stats=$(python3 -I "$here/cpwindow.py" stats "$cam0" "$start" "$end" "$out/traj.txt")
score=NA
if [ "$cps_h" -ge 3 ] && [ -s "$out/traj.txt" ]; then
  (cd "$LAMARIA_EVAL" && "$LAMARIA_PY" evaluate_wrt_control_points.py --estimate "$out/traj.txt" \
     --cp_json_file "$out/cp.json" --device_calibration_json "$data/aria_calibrations/$seq.json" \
     --corresponding_sensor imu --output_path "$out/eval") > "$out/eval.log" 2>&1 || true
  score=$(grep -o 'CP Score: [0-9.]*' "$out/eval.log" | awk '{print $3}' || true); score=${score:-FAIL}
fi
line="$seq ${start}-${end}s cp_score=$score cps=$cps cps_with_height=$cps_h $stats wall=${wall}s sha=$sha md5=$md5 out=$out"
echo "$line" | tee "$out/result.txt"
