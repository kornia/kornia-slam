#!/bin/bash
# The golden gate's runs: the default output of a base and a head build on the EuRoC clip.
#   golden.sh BASE_ROOT HEAD_ROOT CLIP OUT
# Rows: vio (configs/euroc-stereo-imu-vio.ron of each tree; gating), orb (the head's
# .github/golden/orbslam-stereo-imu-sync.ron with both binaries; report-only) and ba (offline-ba
# on each orb run's session; report-only). vio also runs the head binary on
# .github/golden/vio-control.ron: a non-default knob whose output must differ. A row whose base
# and head outputs differ gets a second base run (<row>-base2) to tell a change from noise.
# Every run is one at a time on CPUS through HEAD_ROOT/scripts/eval/run.sh, unpaced beyond the
# app's own 30 frames/s cap. golden_verdict.py reads OUT. Exits 2 on a usage error, else 0.
# Env: BASE_BIN, HEAD_BIN (default <root>/target/release/kornia-slam), ROWS ("vio orb ba"),
#      CPUS (0,1), TIMEOUT (300 s per run).
set -u
if [ $# -ne 4 ]; then
  echo "usage: golden.sh BASE_ROOT HEAD_ROOT CLIP OUT" >&2; exit 2
fi
base_root=$(cd "$1" && pwd) head_root=$(cd "$2" && pwd) clip=$(cd "$3" && pwd) out=$4
base_bin=${BASE_BIN:-$base_root/target/release/kornia-slam}
head_bin=${HEAD_BIN:-$head_root/target/release/kornia-slam}
rows=${ROWS:-vio orb ba}
seq=$clip/MH_01_easy
run_sh=$head_root/scripts/eval/run.sh
golden=$head_root/.github/golden
for f in "$base_bin" "$head_bin"; do
  [ -x "$f" ] || { echo "golden.sh: $f is not an executable" >&2; exit 2; }
done
[ -d "$seq/mav0" ] || { echo "golden.sh: no clip at $seq" >&2; exit 2; }
mkdir -p "$out/runs"
out=$(cd "$out" && pwd)
export RUNS=1 JOBS=1 START_FRAME=0 MAX_FRAMES=0 PACE=app CPUS=${CPUS:-0,1} TIMEOUT=${TIMEOUT:-300}
t0=$(date +%s)
{
  echo "base_sha=$(git -C "$base_root" rev-parse HEAD)"
  echo "head_sha=$(git -C "$head_root" rev-parse HEAD)"
  echo "base_bin_md5=$(md5sum "$base_bin" | cut -d' ' -f1)"
  echo "head_bin_md5=$(md5sum "$head_bin" | cut -d' ' -f1)"
  echo "frames=$(grep -vc '^#' "$seq/mav0/cam0/data.csv")"
  echo "rows=$rows"
} > "$out/golden.env"

has_row() { [[ " $rows " == *" $1 "* ]]; }
run_dir() { echo "$out/runs/$1_MH_01_easy_s0_r1"; }

# slam ARM BIN PRESET [FLAGS]: one app run; run.sh writes its done (rc) and traj.txt.
slam() {
  BIN=$2 RUN_FLAGS=${4:-} "$run_sh" "$1" "$3" "$out/runs" "$seq" || true
}

# ba ARM BIN ORB_ARM: offline-ba on ORB_ARM's session, with that run's run file.
ba() {
  local d=$out/runs/$1 s0 rc
  rm -rf "$d"; mkdir -p "$d"
  s0=$(date +%s)
  timeout "$TIMEOUT" taskset -c "$CPUS" "$2" --config "$(run_dir "$3")/run.ron" offline-ba \
    --session "$out/$3.session" --trajectory-out "$out/$1.ba.txt" > "$d/out.log" 2> "$d/err.log"
  rc=$?
  echo "rc=$rc wall=$(( $(date +%s) - s0 ))" > "$d/done"
  echo "golden.sh: $1 rc=$rc" >&2
}

same() { cmp -s "$1" "$2" && cmp -s "$3" "$4"; }

if has_row vio; then
  preset=configs/euroc-stereo-imu-vio.ron
  slam vio-base "$base_bin" "$base_root/$preset" "--vio-states $out/vio-base.states"
  slam vio-head "$head_bin" "$head_root/$preset" "--vio-states $out/vio-head.states"
  slam vio-ctrl "$head_bin" "$golden/vio-control.ron" "--vio-states $out/vio-ctrl.states"
  if ! same "$(run_dir vio-base)/traj.txt" "$(run_dir vio-head)/traj.txt" \
      "$out/vio-base.states" "$out/vio-head.states"; then
    slam vio-base2 "$base_bin" "$base_root/$preset" "--vio-states $out/vio-base2.states"
  fi
fi
if has_row orb || has_row ba; then
  slam orb-base "$base_bin" "$golden/orbslam-stereo-imu-sync.ron" "--session-out $out/orb-base.session"
  slam orb-head "$head_bin" "$golden/orbslam-stereo-imu-sync.ron" "--session-out $out/orb-head.session"
  if has_row orb && ! cmp -s "$(run_dir orb-base)/traj.txt" "$(run_dir orb-head)/traj.txt"; then
    slam orb-base2 "$base_bin" "$golden/orbslam-stereo-imu-sync.ron" "--session-out $out/orb-base2.session"
  fi
fi
if has_row ba; then
  ba ba-base "$base_bin" orb-base
  ba ba-head "$head_bin" orb-head
  if ! cmp -s "$out/ba-base.ba.txt" "$out/ba-head.ba.txt"; then
    ba ba-base2 "$base_bin" orb-base
  fi
fi
echo "wall=$(( $(date +%s) - t0 ))" >> "$out/golden.env"
