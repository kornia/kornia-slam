# Evaluation scripts

Run the `kornia-slam` app over EuRoC and TUM-VI sequences and score the trajectories it writes,
so a benchmark row can be reproduced from the repository.

```bash
python -m venv .venv && .venv/bin/pip install -r scripts/eval/requirements.txt
.venv/bin/python -m unittest discover -s scripts/eval/tests
```

## Reproduce a benchmark row

```bash
# 1. TUM-VI only: convert the fisheye export to a pinhole EuRoC-layout sequence.
python scripts/eval/tumvi_to_euroc.py data/tumvi/dataset-room1_512_16 data/tumvi-pinhole/room1

# 2. Run one arm: a shipped preset plus knob lines, over one or more sequences.
cargo build --release -p kornia-slam-app
BIN=target/release/kornia-slam VOCAB=weights/ORBvoc.txt KNOBS='mapping: ( execution: Synchronous ),' \
  scripts/eval/run.sh main configs/euroc-stereo-imu-loop.ron runs data/euroc/MH_01_easy data/tumvi-pinhole/room1

# 3. Score every run directory: one JSON line each.
python scripts/eval/score.py runs/main_* > scores.jsonl

# 4. Tabulate one scored file and one metric.
python scripts/eval/table.py scores.jsonl --key traj.txt --metric ate_se3_rmse
```

`run.sh` takes its settings from the environment; the header of each script lists them. `RUNS`
repeats each sequence, `JOBS` caps concurrent runs, `START_FRAME` and `MAX_FRAMES` set the frame
window, `PACE` selects the replay pacing, `CPUS` pins the run with `taskset`. A run directory whose
`done` file holds `rc=0` is skipped, so an interrupted series resumes where it stopped. `run.sh`
exits 1 when any run failed to configure, ended with a non-zero `rc` or went `invalid`.

A run directory holds `run.ron` (the run file), `meta.txt` (arm, sequence, data path, start frame,
repetition, binary md5, pacing, load), `out.log`, `err.log`, `traj.txt`, then `done`
(`rc`, `wall`, `load_end`). The lines `err.log` prints before `Dataset:` are the system
configuration; when they differ from the arm's header (`<OUTDIR>/<ARM>.header`, copied from the
arm's first run that printed `Dataset:` and ended with `rc=0`), the run gets `invalid` in place of
`done`, because a knob did not reach it. A run that stopped before `Dataset:` has no header to
compare and keeps its `rc` in `done`.

The protocol is causal paced replay: each frame is processed once, in order, with only the data
before it, at the pace `PACE` selects (`app`: the app's own pacing, the default).

## Check a VIO change

With the release binary and eval dependencies above, run the four-sequence EuRoC screen on two
available cores. Set `EUROC_ROOT` if the sequences live outside `data/euroc`.

```bash
CPUS=0,1 scripts/eval/check-euroc.sh main configs/euroc-stereo-imu-vio.ron
```

The script runs MH_02_easy, MH_03_medium, MH_04_difficult and V1_02_medium once each, then
repeats them with only the accelerometer noise density multiplied by 1.01. Use a Vio preset
that omits both `imu_noise` and `rig_calibration`. A calibration file can replace the rig's
default IMU noise. The script processes two sequences at a time with every frame included.
Each invocation uses a fresh temporary directory.
Compare the sums of SE(3) ATE RMSE in metres. The absolute difference estimates sensitivity to
the perturbation. Treat gains inside that spread as inconclusive, even on repeatable runs.

Which sequences a change needs, and how much each row moves by noise alone, live in
`impact.toml`: `plan.py --base origin/main` prints the plan for a diff, and `verdict.py` turns the
base and head score files into a `## Dataset A/B` section for the pull request.
The PR shape gate (`pr_shape.py --check dataset`) wants a `### <pipeline> (<tier>)` part for each
planned pipeline and only `Result: pass` lines; paste one verdict per pipeline. The golden
fingerprint covers an EuRoC pipeline at bit-identity, so write that part by hand from the
`golden_verdict.py` output (`### vio (bit-identity)`, the verdict line, then `Result: pass`).
After a dependency bump, run each EuRoC pipeline 3 times with one binary and re-derive its bands
with `verdict.py --measure <pipeline> <score files>`. It prints the pipeline's sequence table for
`impact.toml`. Several files pool into one spread, such as two series of the same binary. A row
whose spread is above its median holds a diverged run, so it gets no band. LaMAria runs once per
arm, so its bands stay hand-set, and `--measure` only reports any spread as non-determinism.

## Output keys

`score.py` writes `status`, `rc`, `wall`, `meta`, `s` (counters from `err.log`: the per-frame time
sum, accepted and applied loop closures, failed pose-graph solves, and the fields of any
`[summary]` line the app prints), and one object per scored file. The
status is `ok`, `failed` (`rc` is not 0: a timeout or crash; its partial trajectory is scored but
kept out of tables), `invalid`, `not done`, or `error` (the run directory could not be read; the
reason is in `error`, and `score.py` exits 1 after scoring the rest). A file that cannot be scored
gets `{"error": reason}`.

| key | meaning |
|---|---|
| `pose` | `body` (TUM trajectories) |
| `n_est`, `n_assoc` | estimated poses, and those associated with a ground-truth pose |
| `total_frames`, `tracked_pct` | cam0 frames with a cam1 partner (all cam0 frames without cam1), and `n_assoc / total_frames` |
| `ate_se3_rmse`, `ate_se3_mean` | ATE (m) after SE(3) alignment, scale fixed: the primary number |
| `ate_sim3_rmse`, `ate_sim3_mean`, `sim3_scale` | ATE (m) after Sim(3) alignment, and its scale |
| `jumps` | consecutive associated pairs whose relative motion differs from ground truth by more than 0.3 m |
| `assoc_error` | present when no pose associates: evo's reason (often a clock or unit mismatch) |
| `rpe1`, `rpe10` | TUM files only: translation RMSE (m) and yaw RMSE (deg) over pose pairs 1 s and 10 s apart |

Scored files:

- `traj.txt`, `traj_smoothed.txt`, `traj_vio.txt`: body poses of the scored frames (tracked
  frames and trusted inertial coasts), written when the binary has the matching output flags
  (`run.sh` adds `--trajectory-out` when `--help` lists it). Stamps and poses come from these
  files alone; `err.log`, when present, only adds the `[summary]` counters under `s`.
- `<file>@crop`, with `score.py --crop-to TEMPLATE`: only the frames the trajectory at `TEMPLATE`
  covers (`{seq}` expands to the sequence), to compare with a system that drops frames.

`table.py` takes one `--key` per table. Its footer counts each status, plus the ok runs with
no entry for the key or no value for the metric, which are in no median.

`evaluate.py` scores a single trajectory without a run directory:

```bash
python scripts/eval/evaluate.py data/euroc/MH_01_easy traj.txt --rpe 1,10
```

## Track dump and inject

`TRACKS_OUT=1` makes `run.sh` pass `--tracks-out <run dir>/tracks.txt` to a `Vio` run: the tracks
each pair gave the window. The knob `frontend: Inject` with `TRACKS_IN=FILE` (`--tracks-in`;
`{seq}` in `FILE` becomes the sequence's directory name) replays such a file in place of the flow
frontend. Replayed tracks give the same trajectory bits as the run that wrote them, so a track swap
between two frontends, or with another system's tracks written in the same layout, isolates the
tracks from the backend. A track id must name one track for the whole run: a tracker that reuses ids
must renumber its tracks first, or the window joins two points into one landmark.

```bash
TRACKS_OUT=1 BIN=target/release/kornia-slam \
  scripts/eval/run.sh flow configs/euroc-stereo-imu-vio.ron runs data/euroc/MH_01_easy
KNOBS='frontend: Inject,' TRACKS_IN='runs/flow_{seq}_s0_r1/tracks.txt' BIN=target/release/kornia-slam \
  scripts/eval/run.sh replay configs/euroc-stereo-imu-vio.ron runs data/euroc/MH_01_easy
python scripts/eval/track_metrics.py runs/flow_*/tracks.txt
```

`track_metrics.py` writes one JSON line per file with the keys `file`, `frames`, `empty_frames`
(frames with no track), `left` and `right` (mean tracks per frame in camera 0 and 1),
`stereo_share` (share of camera-0 tracks that camera 1 also has), `new_left` (camera-0 tracks the
frame before did not have), `track_frames_mean`, `_median`, `_p90` (frames a camera-0 track lives)
and `row_px_median`, `row_px_p90` (`|y_left - y_right|` of a matched pair).

## TUM-VI

The 512×512 16-bit exports in the EuRoC layout are at

```text
https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/dataset-<name>_512_16.tar
```

for example `dataset-room1_512_16`. `tumvi_to_euroc.py` undistorts both cameras from the
equidistant fisheye model to a zero-distortion pinhole (`--focal 190`, `--size 512`, principal
point at the image centre, same orientation) with a bilinear remap of the 16-bit image followed by
its high byte, writes `sensor.yaml` with `T_BS = T_cam_imu⁻¹`, copies `imu0`, and copies `mocap0` to
`state_groundtruth_estimate0`. The stereo-inertial EuRoC presets then run on it unchanged.

At f = 190 px a 512 px image spans ±53° (atan(255.5 / 190)) across each axis, much less than the
fisheye's field of view: the converted sequence drops the image periphery, so its numbers are not
comparable with runs on the raw fisheye images (`configs/tumvi-imu.ron`).
