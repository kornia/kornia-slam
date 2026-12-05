#!/bin/bash
# One-line LaMAria accuracy check on a time window, scored by the official evaluator.
#
#   scripts/lamaria/check.sh <seq> [start_s end_s|end] [tag]
#
# Runs the release binary on the window (2 cores, unpaced), keeps only the control
# points seen inside the window, and prints:
#   <seq> <start>-<end>s cp_score=.. cps=.. frames_without_pose=.. segments=.. exit=.. wall=..s
# With TRAJ= and pseudo-GT, speed_check.py adds the pose-only columns (tilt, scale, fwd_err_max, yaw_rate).
# A binary that exits non-zero gives cp_score=CRASH, its exit code in exit=, and this script exits
# with that code, so callers do not take the run as done.
# Required env: LAMARIA_DATA (dataset root: <seq>/asl, <seq>/ground_truth, ...), LAMARIA_EVAL (a
#      cvg/lamaria checkout), LAMARIA_PY (a Python with the evaluator's requirements, see requirements.txt).
# Optional env: TRAJ (score this world_from_imu file instead of running), BIN (binary), CONFIG (run-file
#      template; @SEQ@ @DATA@ @START@ @END@ are filled in), CPUS, OUT (default $repo/target/lamaria-check),
#      PGT_CALIB (calibration whose cam0 T_b_s turns pseudo-GT into world_from_imu; default the
#      sequence's aria_calibrations JSON).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
seq=${1:?usage: check.sh <seq> [start_s end_s|end] [tag]}; start=${2:-0}; end=${3:-end}; tag=${4:-run}
BIN=${BIN:-$repo/target/release/kornia-slam}
CONFIG=${CONFIG:-$here/lamaria-rig.ron.in}
LAMARIA_DATA=${LAMARIA_DATA:?set LAMARIA_DATA to the LaMAria data root}
LAMARIA_EVAL=${LAMARIA_EVAL:?set LAMARIA_EVAL to a cvg/lamaria checkout}
LAMARIA_PY=${LAMARIA_PY:?set LAMARIA_PY to the evaluator Python}
CPUS=${CPUS:-0,1}
data=$LAMARIA_DATA/$seq; cam0=$data/asl/$seq/aria/cam0/data.csv
sha=$(git -C "$repo" rev-parse --short HEAD); md5=$( [ -n "${TRAJ:-}" ] && echo none || md5sum "$BIN" | cut -c1-8)
out=${OUT:-$repo/target/lamaria-check}/$seq-$start-$end-$tag-$sha; mkdir -p "$out"

end_ron=$([ "$end" = end ] && echo None || echo "Some($end)")
sed -e "s|@SEQ@|$seq|g" -e "s|@DATA@|$LAMARIA_DATA|g" -e "s|@START@|Some($start)|g" -e "s|@END@|$end_ron|g" \
  "$CONFIG" > "$out/run.ron"
echo "bin=$BIN md5=$md5 sha=$sha cpus=$CPUS load=$(cut -d' ' -f1-3 /proc/loadavg)" > "$out/meta.txt"

t0=$(date +%s); rc=0
if [ -n "${TRAJ:-}" ]; then  # score an existing world_from_imu trajectory, no run
  cp "$TRAJ" "$out/traj.txt"; echo "traj=$TRAJ" >> "$out/meta.txt"
else
  taskset -c "$CPUS" "$BIN" --config "$out/run.ron" --no-tui --trajectory-out "$out/traj.txt" \
    > "$out/stdout.txt" 2> "$out/stderr.txt" < /dev/null || rc=$?
  echo "exit=$rc" >> "$out/meta.txt"
  [ -f "$out/traj.txt" ] || : > "$out/traj.txt"  # a crash before the first pose: score as no poses
fi
wall=$(( $(date +%s) - t0 ))

read -r cps cps_h < <(python3 -I "$here/cpwindow.py" cut "$data/ground_truth/sparse/$seq.json" "$cam0" "$start" "$end" "$out/cp.json")
stats=$(python3 -I "$here/cpwindow.py" stats "$cam0" "$start" "$end" "$out/traj.txt")
score=NA
if [ "$rc" != 0 ]; then
  score=CRASH
elif [ "$cps_h" -ge 3 ] && [ -s "$out/traj.txt" ]; then
  (cd "$LAMARIA_EVAL" && "$LAMARIA_PY" evaluate_wrt_control_points.py --estimate "$out/traj.txt" \
     --cp_json_file "$out/cp.json" --device_calibration_json "$data/aria_calibrations/$seq.json" \
     --corresponding_sensor imu --output_path "$out/eval") > "$out/eval.log" 2>&1 || true
  score=$(grep -o 'CP Score: [0-9.]*' "$out/eval.log" | awk '{print $3}' || true); score=${score:-FAIL}
fi
pgt=$data/ground_truth/pseudo_dense/$seq.txt; pgt_calib=${PGT_CALIB:-$data/aria_calibrations/$seq.json}; speed=
if [ -n "${TRAJ:-}" ] && [ -s "$pgt" ]; then  # pose-only columns (tilt, scale, fwd_err, yaw_rate)
  "$LAMARIA_PY" -I "$here/pgt_to_imu.py" "$pgt" "$pgt_calib" "$out/pgt_imu.txt"
  speed=" $("$LAMARIA_PY" -I "$here/speed_check.py" "$out/traj.txt" "$out/pgt_imu.txt")"
fi
line="$seq ${start}-${end}s cp_score=$score cps=$cps cps_with_height=$cps_h $stats$speed exit=$rc wall=${wall}s sha=$sha md5=$md5 out=$out"
echo "$line" | tee "$out/result.txt"
exit "$rc"
