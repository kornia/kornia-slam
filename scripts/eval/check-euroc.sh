#!/bin/bash
# Run the every-frame EuRoC VIO screen and its accelerometer noise twin.
#   check-euroc.sh ARM PRESET.ron
# BIN, EUROC_ROOT and CPUS override the release binary, dataset root and CPU list.
set -euo pipefail
if [ "$#" -ne 2 ] || [[ ! $1 =~ ^[a-zA-Z0-9_.-]+$ ]]; then
  echo "usage: check-euroc.sh ARM PRESET.ron" >&2; exit 2
fi
arm=$1 preset=$2
here=$(cd "$(dirname "$0")" && pwd)
export BIN=${BIN:-"$here/../../target/release/kornia-slam"}
root=${EUROC_ROOT:-"$here/../../data/euroc"}
seqs=(MH_02_easy MH_03_medium MH_04_difficult V1_02_medium)
data=()
for seq in "${seqs[@]}"; do
  [ -d "$root/$seq" ] || { echo "check-euroc.sh: missing $root/$seq" >&2; exit 2; }
  data+=("$root/$seq")
done

# run.sh resumes completed runs by name, even when the preset or binary changed.
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
python - "$preset" "$out/twin.ron" <<'PY'
from pathlib import Path
import re
import sys

preset = re.sub(r'//.*', '', Path(sys.argv[1]).read_text())
# Match default_imu_noise in kornia-sensors/src/rig.rs except for accel_noise (2.0e-3 x 1.01).
noise = ('imu_noise: Explicit((gyro_noise: 1.6968e-4, accel_noise: 2.02e-3, '
         'gyro_bias_noise: 1.9393e-5, accel_bias_noise: 3.0e-3)),')
twin, count = re.subn(r'\bpipeline:\s*Vio\s*\(\s*\(', lambda m: m[0] + noise, preset)
if count != 1 or re.search(r'\b(?:imu_noise|rig_calibration)\s*:', preset):
    sys.exit('check-euroc.sh: expected a Vio preset with the default rig noise (omit imu_noise and rig_calibration)')
Path(sys.argv[2]).write_text(twin)
PY

# Overlap the app's 30 Hz pacing without dropping any frames.
export RUNS=1 JOBS=2 START_FRAME=0 MAX_FRAMES=0 PACE=app DEBUG=0
unset KNOBS RUN_FLAGS
"$here/run.sh" "$arm" "$preset" "$out" "${data[@]}"
"$here/run.sh" "$arm-twin" "$out/twin.ron" "$out" "${data[@]}"
python "$here/score.py" "$out/$arm"*_s0_r1 > "$out/scores.jsonl"
python - "$out/scores.jsonl" "$arm" "${seqs[@]}" <<'PY'
import json
import math
import sys

path, arm, *seqs = sys.argv[1:]
scores = {}
with open(path) as f:
    for line in f:
        row = json.loads(line)
        key = row['arm'], row['seq']
        value = row.get('traj.txt', {}).get('ate_se3_rmse')
        if row['status'] != 'ok' or value is None or not math.isfinite(value) or key in scores:
            sys.exit(f"check-euroc.sh: expected one finite trajectory score for {key}")
        scores[key] = value

if set(scores) != {(name, seq) for name in (arm, arm + '-twin') for seq in seqs}:
    sys.exit('check-euroc.sh: incomplete set of sequence pairs')
base, twin = (sum(scores[name, seq] for seq in seqs) for name in (arm, arm + '-twin'))
for seq in seqs:
    print(f"{seq}  {arm} {scores[arm, seq]:.4f} m  twin {scores[arm + '-twin', seq]:.4f} m")
print(f'{arm} sum {base:.4f} m | twin sum {twin:.4f} m | absolute difference {abs(base - twin):.4f} m')
print('Spread reference 0.05 m. A gain inside the run-to-twin spread is inconclusive.')
PY
