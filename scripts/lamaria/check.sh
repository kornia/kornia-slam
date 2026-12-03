#!/bin/bash
# One-line LaMAria accuracy check on a time window, scored by the official evaluator.
#
#   scripts/lamaria/check.sh <seq> [start_s end_s|end] [tag]
#
# Runs the release binary on the window (2 cores, unpaced), keeps only the control
# points seen inside the window, and prints:
#   <seq> <start>-<end>s cp_score=.. cps=.. frames_without_pose=.. segments=.. worlds=.. resets=.. p95_ms=.. wall=..s
# A `pipeline: Vio` run also writes --vio-states, adds links_p10= (cross-camera links per frame) and,
# with pseudo-GT, the speed_check.py columns (speed, tilt, scale, fwd_err_max, yaw_rate) and the gyro_truth.py ones
# (bg_off, yaw_dr_gap, gyro_floor, turn_slope); TRAJ= gets the pose-only ones.
# Env: TRAJ (score this world_from_imu file instead of running), BIN (binary), CONFIG (run-file template; @SEQ@ @DATA@ @START@ @END@ are filled in),
#      LAMARIA_DATA, LAMARIA_EVAL (cvg/lamaria checkout), LAMARIA_PY, CPUS, OUT, VIO_TRACKS (set: a Vio run also writes --vio-tracks),
#      PGT_CALIB (calibration whose cam0 T_b_s turns pseudo-GT into world_from_imu; default the factory one).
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
  vio=(); grep -q 'pipeline: *Vio' "$out/run.ron" && vio=(--vio-states "$out/states.txt")
  [ -n "${VIO_TRACKS:-}" ] && [ ${#vio[@]} -gt 0 ] && vio+=(--vio-tracks "$out/tracks.txt")
  taskset -c "$CPUS" "$BIN" --config "$out/run.ron" --no-tui --trajectory-out "$out/traj.txt" "${vio[@]}" \
    > "$out/stdout.txt" 2> "$out/stderr.txt" < /dev/null || echo "exit=$?" >> "$out/meta.txt"
fi
wall=$(( $(date +%s) - t0 ))

# R_01_easy and R_03_easy ship pseudo-GT but no control points: score NA, the pseudo-GT columns still run.
cps=NA; cps_h=0; sparse=$data/ground_truth/sparse/$seq.json
[ -s "$sparse" ] && read -r cps cps_h < <(python3 -I "$here/cpwindow.py" cut "$sparse" "$cam0" "$start" "$end" "$out/cp.json")
stats=$(python3 -I "$here/cpwindow.py" stats "$cam0" "$start" "$end" "$out/traj.txt")
score=NA
if [ "$cps_h" -ge 3 ] && [ -s "$out/traj.txt" ]; then
  (cd "$LAMARIA_EVAL" && "$LAMARIA_PY" evaluate_wrt_control_points.py --estimate "$out/traj.txt" \
     --cp_json_file "$out/cp.json" --device_calibration_json "$data/aria_calibrations/$seq.json" \
     --corresponding_sensor imu --output_path "$out/eval") > "$out/eval.log" 2>&1 || true
  score=$(grep -o 'CP Score: [0-9.]*' "$out/eval.log" | awk '{print $3}' || true); score=${score:-FAIL}
fi
# Vio counters from the [summary] lines; NA for a run that prints none.
field() { grep -ho "^\[summary\] $1 .*" "$out/stderr.txt" 2>/dev/null | grep -o " $2=[0-9.]*" | head -1 | cut -d= -f2 || true; }
resets=$(field vio resets); p95=$(field vio_ms p95)
speed=""
if [ -s "$out/states.txt" ]; then  # 10th percentile of the per-frame cross-camera links (last column)
  speed=" links_p10=$(python3 -I -c 'import sys; v=sorted(int(l.split()[-1]) for l in open(sys.argv[1]) if l[0] != "#"); print(v[len(v)//10] if v else "NA")' "$out/states.txt")"
fi
pgt=$data/ground_truth/pseudo_dense/$seq.txt; pgt_calib=${PGT_CALIB:-$data/aria_calibrations/$seq.json}
if [ -s "$out/states.txt" ] && [ -s "$pgt" ]; then
  "$LAMARIA_PY" -I "$here/pgt_to_imu.py" "$pgt" "$pgt_calib" "$out/pgt_imu.txt"
  speed="$speed $("$LAMARIA_PY" -I "$here/speed_check.py" "$out/states.txt" "$out/pgt_imu.txt")"
  speed="$speed $("$LAMARIA_PY" -I "$here/gyro_truth.py" "$out/states.txt" "$LAMARIA_DATA" "$seq" --calib "$pgt_calib")"
elif [ -n "${TRAJ:-}" ] && [ -s "$pgt" ]; then  # pose-only columns (tilt, scale, fwd_err, yaw_rate)
  "$LAMARIA_PY" -I "$here/pgt_to_imu.py" "$pgt" "$pgt_calib" "$out/pgt_imu.txt"
  speed="$speed $("$LAMARIA_PY" -I "$here/speed_check.py" "$out/traj.txt" "$out/pgt_imu.txt")"
fi
line="$seq ${start}-${end}s cp_score=$score cps=$cps cps_with_height=$cps_h $stats resets=${resets:-NA} p95_ms=${p95:-NA}$speed wall=${wall}s sha=$sha md5=$md5 out=$out"
echo "$line" | tee "$out/result.txt"
