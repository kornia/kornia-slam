#!/bin/bash
# One LaMAria sequence from a seed trajectory to its CP score: the offline chain behind the scored rows.
#
#   scripts/lamaria/reproduce.sh <seq>
#
# Stages: front end (sd_ref/frontend.py), revisits (sd_ref/revisit.py), pose graph (sd_ref/pgo.py),
# session-build (which matches the SIFT tracks, --sift-tracks), offline-ba, densify, check.sh. Prints one
# line per stage (wall seconds), then check.sh's result line last.
# Required env: SEED (world_from_imu at every image, `stamp_ns tx ty tz qx qy qz qw`), LAMARIA_DATA,
#      LAMARIA_EVAL, LAMARIA_PY (as check.sh; LAMARIA_PY also runs pgo.py), CV2_PY (a Python with OpenCV,
#      for frontend.py and revisit.py, and with RAW=1 npz_extra_tracks.py). See requirements*.txt.
# Optional env: BIN (kornia-slam binary, default target/release/kornia-slam), CPUS (default 0,1),
#      OUT (default target/lamaria-reproduce), CONFIG (run-file template, default offline-ba.ron.in),
#      CHECK (the scoring script, default check.sh),
#      RAW=1 (solve on tracks from the raw fisheye images of sd_ref/raw_keyframes.py, made by frontend.py
#      --raw and sd_ref/npz_extra_tracks.py; revisits and the pose graph stay on the crops).
# A stage whose output exists is skipped, so an interrupted run resumes. Use a separate OUT for each track source.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
seq=${1:?usage: reproduce.sh <seq>}

need_env() {
  local name=$1 what=$2
  [ -n "${!name:-}" ] || { echo "reproduce.sh: set $name to $what" >&2; exit 2; }
}
need_file() {
  [ -e "$1" ] || { echo "reproduce.sh: $2 not found: $1" >&2; exit 2; }
}
need_env SEED "the seed trajectory (world_from_imu at every image)"
need_env LAMARIA_DATA "the LaMAria data root"
need_env LAMARIA_EVAL "a cvg/lamaria checkout"
need_env LAMARIA_PY "the evaluator Python (pycolmap, pyceres)"
need_env CV2_PY "a Python with OpenCV"
BIN=${BIN:-$repo/target/release/kornia-slam}
CONFIG=${CONFIG:-$here/offline-ba.ron.in}
CHECK=${CHECK:-$here/check.sh}
CPUS=${CPUS:-0,1}
RAW=${RAW:-0}
need_file "$SEED" "SEED"
need_file "$LAMARIA_DATA/$seq" "sequence folder"
need_file "$LAMARIA_EVAL/evaluate_wrt_control_points.py" "LAMARIA_EVAL evaluator"
# The run file is read relative to its own folder and check.sh scores from inside LAMARIA_EVAL, so
# every path handed on is absolute.
SEED=$(realpath "$SEED"); LAMARIA_DATA=$(cd "$LAMARIA_DATA" && pwd); export LAMARIA_DATA
case $LAMARIA_DATA in *[\&\|\"\\]*)
  echo "reproduce.sh: LAMARIA_DATA must not contain & | \" or \\: $LAMARIA_DATA" >&2; exit 2 ;; esac
need_file "$BIN" "BIN (build with: cargo build --release -p kornia-slam-app)"
need_file "$CONFIG" "CONFIG"
# Only the raw front end reads the raw images, so a run that has its tracks resumes without them.
if [ "$RAW" = 1 ] && [ ! -s "${OUT:-$repo/target/lamaria-reproduce}/$seq/raw.tracks.npz" ]; then
  need_file "$LAMARIA_DATA/$seq/asl_raw/$seq/aria/cam1/data.csv" "raw keyframe images (sd_ref/raw_keyframes.py)"
fi
case $RAW in 0|1) ;; *) echo "reproduce.sh: RAW must be 0 or 1, not $RAW" >&2; exit 2 ;; esac
# The solver's pixel noise must fit the tracks. This script does not parse RON: the setting may appear only as the
# line that it fills in, and any other form is refused. Without the setting the solver expects crop tracks.
if [ "$RAW" = 1 ] || grep -q raw_fisheye_noise "$CONFIG"; then
  [ "$(grep -c raw_fisheye_noise "$CONFIG")" = 1 ] && ! grep -qF '/*' "$CONFIG" \
    && grep -qE '^[[:space:]]*raw_fisheye_noise: @RAW@,?$' "$CONFIG" || {
    echo "reproduce.sh: $CONFIG must have raw_fisheye_noise once, as the line 'raw_fisheye_noise: @RAW@,'," \
      "and no block comments" >&2; exit 2; }
fi
for py in "$LAMARIA_PY" "$CV2_PY"; do
  command -v "$py" > /dev/null || { echo "reproduce.sh: not executable: $py" >&2; exit 2; }
done
export LAMARIA_REPO=${LAMARIA_REPO:-$LAMARIA_EVAL}

out=${OUT:-$repo/target/lamaria-reproduce}/$seq; mkdir -p "$out/logs"; out=$(cd "$out" && pwd)
# Older scripts used 0 (or no marker) for Python crop tracks. Keep 1 for raw tracks and
# write sift to the same file so older scripts also refuse to reuse a Rust session.
track_mode=sift; raw_noise=false
if [ "$RAW" = 1 ]; then track_mode=1; raw_noise=true; fi
if [ "$(cat "$out/raw_mode" 2> /dev/null)" != "$track_mode" ]; then
  if [ -e "$out/run.ron" ] || [ -s "$out/session.cbor" ] || [ -s "$out/kf.txt" ] || [ -s "$out/traj.txt" ]; then
    echo "reproduce.sh: $out has a different or unknown track source; use another OUT" >&2; exit 2
  fi
  echo "$track_mode" > "$out/raw_mode.part"; mv -f "$out/raw_mode.part" "$out/raw_mode"
fi
# @RAW@ only in its setting, and @DATA@ last: nothing in a path is replaced.
sed -e "/^[[:space:]]*raw_fisheye_noise:/s|@RAW@|$raw_noise|" -e "s|@SEQ@|$seq|g" -e "s|@DATA@|$LAMARIA_DATA|g" "$CONFIG" > "$out/run.ron"
echo "seq=$seq sha=$(git -C "$repo" rev-parse --short HEAD) bin_md5=$(md5sum "$BIN" | cut -c1-8) cpus=$CPUS seed=$SEED"

# stage <name> <output> cmd...: runs cmd pinned to CPUS unless <output> exists; logs to logs/<name>.log.
# Sets ran to 1 if cmd ran.
stage() {
  local name=$1 product=$2; shift 2
  ran=0; if [ -s "$product" ]; then echo "stage $name skipped (exists)"; return; fi
  local t0; t0=$(date +%s)
  taskset -c "$CPUS" "$@" > "$out/logs/$name.log" 2>&1 || {
    echo "reproduce.sh: stage $name failed, see $out/logs/$name.log" >&2; tail -n 5 "$out/logs/$name.log" >&2; exit 1; }
  ran=1; echo "stage $name wall=$(( $(date +%s) - t0 ))s"
}
# finish <part> <output>: gives what the last stage wrote its final name. An output takes that name only once it is
# complete, so a killed stage runs again and what it left never replaces a finished file.
finish() { if [ "$ran" = 1 ]; then mv -f "$1" "$2"; fi; }

sd=$here/sd_ref
stage front "$out/front.tracks.npz" "$CV2_PY" -I "$sd/frontend.py" "$LAMARIA_DATA" "$seq" "$SEED" "$out/front.part"
finish "$out/front.part.desc.npz" "$out/front.desc.npz"; finish "$out/front.part.tracks.npz" "$out/front.tracks.npz"
stage revisit "$out/revisit.npz" "$CV2_PY" -I "$sd/revisit.py" "$SEED" "$out/front" "$out/revisit.part"
finish "$out/revisit.part.npz" "$out/revisit.npz"
stage pgo "$out/pgo.kf.txt" "$LAMARIA_PY" -I "$sd/pgo.py" "$SEED" "$out/front" "$out/revisit" "$out/pgo.kf.txt.part"
finish "$out/pgo.kf.txt.part" "$out/pgo.kf.txt"
# session-build matches the crops itself. It cannot read the raw images, so their tracks come from the front end.
track_args=(--sift-tracks)
if [ "$RAW" = 1 ]; then
  tracks=$out/raw.tracks.txt; track_args=(--extra-tracks "$tracks")
  stage raw-front "$out/raw.tracks.npz" "$CV2_PY" -I "$sd/frontend.py" "$LAMARIA_DATA" "$seq" "$SEED" "$out/raw.part" --raw
  rm -f "$out/raw.part.desc.npz"; finish "$out/raw.part.tracks.npz" "$out/raw.tracks.npz"
  stage tracks "$tracks" "$CV2_PY" -I "$sd/npz_extra_tracks.py" "$LAMARIA_DATA" "$seq" "$out/raw" "$tracks.part"
  finish "$tracks.part" "$tracks"
fi
stage session "$out/session.cbor" "$BIN" --config "$out/run.ron" session-build --poses "$out/pgo.kf.txt" \
  --no-orb "${track_args[@]}" --revisit "$out/revisit.npz" --out "$out/session.cbor.part"
finish "$out/session.cbor.part" "$out/session.cbor"
stage offline-ba "$out/kf.txt" "$BIN" --config "$out/run.ron" offline-ba --session "$out/session.cbor" \
  --trajectory-out "$out/kf.txt.part" --report "$out/report.json"
finish "$out/kf.txt.part" "$out/kf.txt"
stage densify "$out/traj.txt" "$BIN" densify --keyframes "$out/kf.txt" --frames "$SEED" --out "$out/traj.txt.part"
finish "$out/traj.txt.part" "$out/traj.txt"
result=$(TRAJ=$out/traj.txt OUT=$out/check CPUS=$CPUS BIN=$BIN "$CHECK" "$seq" 0 end reproduce | tail -n 1)
echo "$result"
# check.sh reports an evaluator failure as cp_score=FAIL and still exits 0.
[[ $result =~ cp_score=[0-9] ]] || { echo "reproduce.sh: no CP score, see $out/check" >&2; exit 1; }
