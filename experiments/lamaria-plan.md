# LaMAria #1 with a refined on-device trajectory

## Context
Two read-only Fable reviews (2026-12-03) found an architecture gap of about 70 points, not a tuning gap: our last measured LaMAria mean is about 7, and the board's top mean is 81.1. The leaders' score comes from a whole-recording VI-BA with time-varying calibration, a pose for every image and no breaks.
The owner wants real time on the device, so we do not build an offline pipeline: one kornia-slam process gives a causal pose in real time, and a background refiner on the same device produces the submitted trajectory.
The Fable planner (high effort) wrote the plan below. The owner chose Fable for planning only: the Opus implementer runs each stage verbatim.

Sources: notebook `/home/edgar/dev/split/.pr180-fix/notebook/` lamaria-review-2026-12-03{,-code,-research}.md.

## Owner amendments (2026-12-03), these override the Fable plan where they conflict
1. **Target: top mean 81.1.** The plan's own estimate (60-75 on four categories, Moving 0-20) does not reach it. Add stage **SM (Moving-platform research)**: a Fable read-only card, run in parallel with S0-S2, that finds a non-GPS mechanism for Moving platform (separating platform motion from head motion in the IMU, vision-only segments, cabin-fixed vs world-fixed features) with numbers from the literature. Without it 81.1 is out of reach, so its answer decides whether Moving work joins the stage list.
2. **Runs: only what gives the most value, fast.** No long dataset runs to make progress.
   - Prefer, in order: offline tools on saved outputs → ≤ 5 min windows → full-length runs.
   - Full-length gates are cut from 4 batches to 2 milestones (after S1+S2+S4-S6, and after S7+S8), each on the 3 locally available raw-VRS sequences (R_01, R_03, R_11) plus at most 2 more, 1 run each unless a verdict is within noise.
   - Hold-out check only before a submission.
   - Download a VRS sequence only when a stage cannot proceed without it, one at a time, and keep the disk under 95 %.
3. **Extra inputs** (imu-left accelerometer, camera temperature/exposure/gain): not now; revisit as a later stage after S5.
4. **SIFT-class float descriptors**: allowed in the background matcher, only as the S2 fallback, and their cost is measured against the background budget.
5. Still open (asked at the stage that needs them): finalisation time after the last frame (plan assumes ≤ 10 % of the recording on 2 cores); the S0b demo upload to the site (owner's account); S3a preset change and posting the issue drafts; organisers' question on GPS/anonymous entries.

## Why a month gave no LaMAria progress (honest)
- The LaMAria score has not moved since 2026-11-23 (≈7). The time went to the #180 split/merge, EuRoC, process and reviews.
- No fast, trusted, automatic loop: the scorer was never validated (pseudo-GT scores 67.6), runs are non-deterministic, full-length runs take an hour, and every step waited on a plan, a card or an approval.
- Work was spread over 100+ worktrees, notebooks outside the repo and many branches; nothing produced an end-to-end submission file.

## Working method (Claude Code best practices applied)
1. **Verification target first.** Before any feature: one command, `scripts/lamaria/check.sh <seq> [window]`, in the kornia-slam repo. It runs the release binary on a short window (≤ 5 min wall, deterministic: `--seed`, sync where needed), writes the trajectory, runs the official evaluator, and prints one line: `CP score, CPs triangulated, frames without pose, segments, wall`. Its first acceptance test is S0 (pseudo-GT at 20 Hz ≥ 95; demo estimate equals the site). Every later step is judged only by this command plus the EuRoC check (`check-euroc.sh`, 3 short sequences, ≤ 10 min).
2. **End-to-end slice in week 1.** Produce a valid submission file for R_11 (local VRS) with today's code — every image posed, one component, factory rig — and score it. Then improve the number. No stage starts before a scored file exists.
3. **Explore → plan → code → commit, small.** Each step is a ≤ ~400-line change with a test, committed when `check.sh` and the unit tests are green. Tests first where the behaviour is checkable (densify: frames_without_pose = 0; bridge: components = 1; export: stamp_pairs_over_1ms = 0).
4. **One branch, one worktree:** `feat/lamaria-on-device` in `/home/edgar/dev/split/kornia-slam-lamaria-od`. Delete the stale worktrees and targets (after listing them for the owner). Results go into the repo (`experiments/lamaria-progress.md`, one line per commit: sha, seq, CP score), not into scattered notebooks.
5. **One score log, visible.** `experiments/lamaria-progress.md` is the single progress tracker; a stage is done when its line shows the predicted number.
6. **Pre-authorised inside the rules** (owner go on approval): short-window runs (≤ 4 at a time, 2 cores), local builds, commits on the feature branch, deleting stale local worktrees after listing. Still ask: push/PR, posting, site upload, VRS downloads, merges.
7. **Agents only where they pay.** The Opus implementer runs a stage end to end in the one worktree, iterating against `check.sh` until green or a kill rule fires. Fable only for a redesign after a kill rule, and for SM. No per-stage plan/card ceremony beyond the stage's predictions copied into the commit message.
8. **Context hygiene.** One stage per session or `/clear` between stages; the handoff is the progress file plus the plan, not long chat summaries. A `CLAUDE.md` section in the repo records the commands (`check.sh`, `check-euroc.sh`, build flags) so every session starts from the same loop.
9. **Fail fast.** If a stage misses its prediction twice, stop and report with the numbers; do not tune.

## Stage −1: setup hygiene (before S0; I do it directly, about 1 hour, no agents)
Source: current Claude Code docs (code.claude.com/docs/en/ memory, skills, sub-agents, plugins/measure, hooks-guide, best-practices), checked 2026-12-03, CLI 2.1.333.
1. **Plugins** (69 enabled; each adds always-on skill/agent descriptions to every session).
   - Measure first: `/context all` and `claude plugin details <name>` on the biggest.
   - Update: `claude plugin marketplace update`, then `claude plugin update <plugin>@<marketplace>` for every kept plugin (there is no update-all).
   - Disable (reversible, `claude plugin disable`), not uninstall: csharp/php/ruby/swift/kotlin/jdtls/gopls/lua/typescript LSPs, laravel-boost, firebase, terraform, discord, telegram, imessage, fakechat, gitlab, asana, cwc-makers, math-olympiad, math-proof, mcp-tunnels, mcp-server-dev, agent-sdk-dev, explanatory/learning-output-style, ralph-loop, code-modernization, frontend-design, playground, nvidia-skills (re-enable for Orin work), and the synced marketing/finance/legal/design/product-management/productivity/data/cowork bundles.
   - Keep: rust-analyzer-lsp, pyright-lsp, clangd-lsp (reference C++ code), github, context7, code-review, pr-review-toolkit, commit-commands, hookify, claude-md-management, claude-code-setup, skill-creator, plugin-dev, superpowers, feature-dev, security-guidance, session-report, project-artifact, caveman, serena, playwright, onirik-skills, linear.
   - Pass: `/context all` shows the skill/agent listing at least halved; record before/after tokens in the progress file.
2. **`slam-experiment` skill** (stale: old slam-viba paths, owner approval per card). Rewrite to: the card lives in the commit message plus one line in `experiments/lamaria-progress.md`; verification = `check.sh` / `check-euroc.sh`; predictions and kill rules stay; no per-card approval inside an approved plan; add `when_to_use`; under 150 lines.
3. **Agents.** `implementer`: add `skills: [slam-experiment]`, the kornia-slam verification commands and the build flags (`CARGO_BUILD_RUSTC_WRAPPER=`, `-j2`), drop xlerobot-only lines, effort high for SLAM stages. `planner`: same skill, and "every plan names the check.sh command that judges it".
4. **Repo docs** (kornia-slam CLAUDE.md 112 + AGENTS.md 48 lines, under the 200-line guidance): add a short "Accuracy checks" section with `scripts/lamaria/check.sh`, `scripts/eval/check-euroc.sh` and the build flags, on the feature branch. Add `.claude/settings.json` on the branch with a `PreToolUse` Bash hook that blocks `git commit` when `cargo fmt --all -- --check` fails (fast, deterministic).
5. **Memory.** MEMORY.md index → only live entries. Update `goal-top-of-lamaria` (target 81.1 mean, on-device refined trajectory, board facts dated 2026-12-03). Delete or fold superseded ones (merge-gate-lamaria-top3, pr180-stack-plan, handoff-2026-12-02, Nov LaMAria plan details); keep flux/xlerobot entries but move them below a "other projects" heading.
6. **Stale notes.** Prepend "STALE 2026-12-03, see notebook/lamaria-review-2026-12-03.md" to lamaria-top-entries*.md, lamaria-published.md, lamaria-gap.md, visloc-rs-study.md, gap-ledger.md.
7. **Worktrees.** List the ~150 worktrees under /home/edgar/dev/split with branch, merged-or-not and target/ size; show the owner the delete list; after the go, remove merged ones and their target/ dirs (disk 95 %).

## Execution
- Order: Stage −1 → S0 (+ check.sh) → end-to-end R_11 slice → S2 (decides the design) → S1 → S3 (parallel lane) → S4 → S5 → S6 → S7 → S8 → S9 → S10 (→ S11). SM (Fable research) in parallel from the start.
- On approval: save this file as `experiments/lamaria-plan.md` on the feature branch.

---

## Fable plan (verbatim, 2026-12-03)

Aliases: M = /home/edgar/dev/split/kornia-slam-bl-main/crates/kornia-slam/src, A = /home/edgar/dev/split/kornia-slam-bl-main/apps/kornia-slam-app/src, T = /home/edgar/dev/split/kornia-slam-bl-pr180/crates/kornia-slam/src, K = /home/edgar/.cargo/git/checkouts/kornia-rs-0edb86845af2bca0/1740a10/crates, B = /home/edgar/dev/.flux-connect-scratch/bench, P = /home/edgar/dev/split/.pr180-fix, R = /home/edgar/data/runs/euroc-baseline-2026-12-02.

### Goal
One process, two threads: a causal tracker that never resets (core 1), and a background refiner (core 2) that re-matches keyframes and solves a global VI-BA with calibration states.
At session end it writes a pose for every image, in the factory rig. EuRoC gates every online change.

### Architecture decision
- **Tracker for LaMAria: generalise `M/odometry/`** (Basalt-style KLT fixed-lag smoother with first-estimate marginal prior) to raw-fisheye, non-rectified cameras. Reasons:
  - Every described entry ≥ 70 seeds from a Basalt-class VIO; ORB-SLAM3 scores 10.0, and our OrbSlam path gives up 30-143 times per hard sequence.
  - It runs in the tracking thread, so core 2 is free. The OrbSlam path's async local mapping would compete with the refiner.
  - KLT tracks are sub-pixel.
- **Refiner: grow `M/mapping/global_vi_ba/`** into an in-process worker behind a narrow input (keyframe packet + IMU). Any odometry can feed it, so it is built and gated on recorded seeds before the tracker is ready.
- **No pose feedback to the tracker in v1.** The refiner publishes `T_refined_from_odom` (map→odom pattern). This keeps the async-merge defect class out of the LaMAria path.
- **Refiner schedule is driven by keyframe count, not wall clock**, so a replay is deterministic. Degradation is the only wall-clock path, and it is counted.

### Verified in code vs assumed
Verified:
- 10 000-keyframe cap: M/mapping/global_vi_ba/mod.rs:43. 8 time slices: mod.rs:106-114.
- Calibration is a dense border, with rotation, focal and symmetric gyro only: M/mapping/global_vi_ba/reduced.rs:1-7, M/mapping/ba/calibration_states.rs:21-111.
- No IMU edge across a re-seed: M/mapping/global_vi_ba/imu_edges.rs:36-60. #180 had `bridge_segments` and a clock offset: T/mapping/global_vi_ba/imu_edges.rs:36-48, T/mapping/calibration_states.rs:46.
- Keyframe-only export: A/session.rs:201. The recorder already sees every frame stamp: A/session.rs:40. The global BA is pinhole-only: M/mapping/session.rs:44-58, M/mapping/global_vi_ba/problem.rs:643.
- The Vio pipeline is rectified-pinhole only and restarts on a refused frame: M/odometry/frontend.rs:1-4, linearize.rs:229, mod.rs:360-416.
- Pose gate defaults to Reject: M/tracking/pose_gate.rs:25-29. Cold re-seed default: M/system/recovery.rs:59-70.
- Async merge sites: M/system/mod.rs:841, :995-1044, :3599-3606; M/mapping/local_mapping.rs:679-689.
- kornia-rs at the pin has what we reuse: `project_with_jacobian` (K/kornia-3d/src/camera/model.rs:41, fisheye624.rs:220), `corner_sub_pix` (K/kornia-imgproc/src/features/corner_subpix.rs:74), `clahe` (K/kornia-imgproc/src/clahe.rs:215), a `features/sift/` module.
- Evaluator: 1 ms association (B/lamaria/repo/lamaria/structs/trajectory.py:288-290); a CP with no posed image is untriangulated (control_point.py:203-208).
- Solver cost: 3.2-5.2 s per LM iteration at 0.59-1.35 M observations, about 4-5 µs per observation, one thread (P/offbridge/results.txt, #180 binary).
- Pseudo-GT interpolated to 20 Hz scores 67.6 on 1_19 (P/cardAG/budget/diag-pgt20hz-sequence_1_19.txt), while the 60 s oracle gives 96. The scorer or the frame convention is wrong somewhere.

Assumed (from the review notes or literature, not re-checked):
- SLAM Dunk ablation numbers. Its README confirms only "69.1 to 82.4"; it publishes no per-sequence scores and no trajectories.
- Basalt's generic-camera cross-view check.
- Vio per-frame time (never benchmarked). Refiner matching cost.
- M/mapping/ba/schur.rs:345 and M/tracking/policy.rs:381-390 as the audit cites them.

### Stages (each one PR unless noted)

**S0. Scorer truth and lost-CP count.** No repo code; Python on saved outputs only.
- a. Find the convention that makes 20 Hz pseudo-GT score right. Try `--corresponding_sensor imu|cam0` and the sideways frame (cvg/lamaria issue 20). Prediction: 1_19 67.6 → ≥ 95, with 14/14 CPs triangulated. Kill: < 90 under every convention; then pseudo-GT is no ceiling and only (b) counts.
- b. Score the demo estimate locally (`quickstart.sh`, 6 GB, in its own new directory). The owner uploads the same file to the site, which accepts training sequences. Pass: |site − local| ≤ 0.1.
- c. Write a script that counts, per CP, the detection images that have a pose within 1 ms. Run it on P/gateH0/out/*/traj.txt and the P/offbridge keyframe trajectories. Prediction: keyframe-only export poses ≤ 20 % of detection images; online trajectories leave ≥ 10 % of CPs with fewer than 2 posed views on 4_10 and 4_11 (66 % tracked).

**S1. Export: every image, one component.**
- Files: M/mapping/session.rs (dump v3 with all frame stamps); new M/mapping/global_vi_ba/densify.rs; M/mapping/global_vi_ba/imu_edges.rs:36-60 (port `bridge_segments` from T); A/session.rs:201 (`write_frame_trajectory`); A/main.rs:342.
- Design: non-keyframe poses come from two-ended IMU preintegration between refined keyframe states, with refined biases. Reuse `PreintegratedImu::from_measurements` as in imu_edges.rs:100-118. The same integration runs backwards before the first keyframe and forwards after the last.
- Why not the alternatives: ORB-SLAM3 `SaveTrajectoryEuRoC` keeps the online relative-pose error. Per-frame BA states cost 10x the columns for a gain under 1 cm; the IMU error over 0.5 s is about 3 mm against the 5 cm score-100 threshold.
- Stamps: the left image's device ns. Counter `stamp_pairs_over_1ms` must be 0.
- Predictions: `frames_without_pose` = 0; `components` = 1; 1_19 offline CP 3.7 → ≥ 20 (the BR arm measured 24.2).
- Kill: CP below the keyframe-only export.
- EuRoC: offline path only; defaults bit-identical (goldens).

**S2. Observation-precision fork. This can change the design.** Tool only.
- Files: new subcommand `session-build` (A/main.rs:96, new A/session_build.rs). Input: dataset, a pose file (pseudo-GT), a feature source. Output: a SessionDump. Add a `fix_poses` knob to `OfflineBaConfig` (M/mapping/global_vi_ba/mod.rs:55).
- Sources: ORB with `VisualInformation::OctaveScaled`; ORB plus `corner_sub_pix`; KLT tracks (`RigFlow`, M/tracking/flow_tracker.rs). Keyframes every 0.5 s; lags 1, 2, 4, 8, 16, 32. Pinhole export.
- Sequences: R_11_5cp, 1_19, 1_20, full length. Each BA ≤ 5 min (30-iteration cap).
- Measures: a. structure-only residual at pseudo-GT poses; b. free VI-BA seeded at pseudo-GT, CP score; c. per-slice focal with poses fixed.
- Predictions: (a) median px: ORB 0.8-1.2, sub-pixel ORB 0.45-0.7, KLT 0.2-0.4. (b) 1_19 CP: KLT ≥ 85, ORB 65-80. Counter: observations kept at 3 px ≥ 85 % (today 24-76 % are dropped). (c) focal drift 0.05-0.15 % (paper: 0.08-0.11 %).
- Decision rule, fixed now: ORB within 5 CP of KLT on 3/3 → keep the ORB matcher. Else sub-pixel ORB within 5 → add refinement. Else KLT-chained tracks as BA observations, ORB only for revisits. KLT (b) < 80 on 1_19 → stop: the solver or scorer is the limit; (owner amendment 4: SIFT-class fallback allowed, cost measured).

**S3. EuRoC gate made trustworthy.** Two small PRs, a parallel lane, before any online change.
- 3a. Pose-gate preset bug. Add `tracking_loss: (pose_gate: Disabled)` to `configs/euroc-stereo-imu-loop.ron` (shipped-config change: maintainer OK per AGENTS.md). Prediction: V2_01 11.7 → ≤ 0.16 m; rejects 727 → 0. Root fix after: run `Innovation(Observe)` and log NIS; the scale of 12.5 means the innovation covariance is about 12x too small; fix the covariance, not the threshold. Prediction: rejects ≤ 1 % on V2_01.
- 3b. Async keyframe-pose defect. Land #264 and #265. Trace V1_03 frames 200-260 (`--trace-out`). Candidates: `refine_inertial_init` (M/system/mod.rs:3594-3596); flow keyframes not re-judged by ORB (:2026, :3081); no visibility on flow frames (:2019). Fix behind a knob. Predictions: frames 216-247 summed squared error 19.7-30.5 → ≤ 3 m²; bad frames 13-16 → ≤ 6; V1_03 0.206 → ≤ 0.13 m. Kill: the counter moves and ATE does not.
- 3c. Baseline `pipeline: Vio` on 11 sequences, 3 runs. No code.

**S4. Refiner core. Two PRs.**
- 4a. Sparse chunk states, no cap. Move per-chunk camera states out of the dense border (reduced.rs:652-717) into the banded sparse system; join chunks with random-walk factors; add cam1 translation; cam0-IMU stays fixed as the gauge. Chunks of 5 s (SLAM Dunk idea, no code; AGPL). Only global IMU and clock states stay in the border (≤ 20 columns). Delete `MAX_KEYFRAMES`; keep `MAX_SYSTEM_ENTRIES` as the memory guard. Solver: keep faer sparse Cholesky plus landmark Schur (time-banded, O(n·b²), exact, deterministic). Rejected: PCG, iSAM2.
- 4b. Native fisheye. Raw-pixel residual with `CameraModel::project_with_jacobian`, 1 px sigma in raw pixels (ORB-SLAM3 `KannalaBrandt8`, Basalt generic cameras), replacing `pinhole_point_jacobian` (problem.rs:643) and the 80° cap (M/rig.rs:24) inside the BA.
- Predictions on S2's winning sessions: 5 s chunks against 8 slices +5 to +10 CP; whitened residual per incidence bin flat within ±15 %; synthetic 48 min graph (extend `synthetic_walk.rs`, 5760 keyframes): factor nonzeros ≤ 2^25, one iteration ≤ 25 s on one core, RSS ≤ 2 GB.
- Kill: focal drift estimate > 0.5 % (states absorbing drift).

**S5. IMU intrinsics and clocks.** Full gyro 3x3; accelerometer scale and misalignment; `td` camera-IMU and `td` cam0-cam1. Port T/mapping/calibration_states.rs:46 and T/mapping/global_vi_ba/imu_edges.rs:162. References: OpenVINS flags, VINS-Fusion `td`. Predictions: gyro +2 to +5, accelerometer +2 to +3, clocks +1 to +2 CP; gyro scale repeats within 1e-4 across two runs. Kill: total < +1 with the whitened IMU residual unchanged.

**S6. Factory-rig export.** Per keyframe, rig PnP under the factory rig and intrinsics against the refined landmarks (reuse M/tracking/pose_estimation/rig_pnp.rs:117), then densify as in S1. Prediction: +1 to +5 CP once chunk extrinsics are on; median reprojection under the factory rig ≤ 1.2x the refined one. Catches: BA cost improves while CP falls.

**S7. Never-reset tracker on raw fisheye. Three PRs.**
- First, a cheap kill test of the alternative: OrbSlam path with `boundary: Marginal`, `pose_inertial` and `keep_inertial`, on 1_19 400-500 s and 4_11 300-360 s. If give-ups = 0, heading step ≤ 3° and total CPU ≤ 1.3 cores, keep OrbSlam and skip 7a and 7b (expected to fail).
- 7a. Generic camera in the window: M/odometry/linearize.rs:229, window.rs:29-34.
- 7b. Frontend: independent KLT tracks per camera; cross-camera link gated by epipolar distance on bearings, replacing the row gate (frontend.rs:1-4); landmarks triangulated over time; CLAHE as a knob (S10).
- 7c. Never restart on vision loss: keep the window and the prior, IMU-only frames, zero-velocity factor when still (crates/kornia-factors/src/inertial/stationary.rs; OpenVINS ZUPT). Restart only on a non-finite state or an IMU gap. Dynamic start reuses M/inertial/initialization/.
- Budget: p95 ≤ 35 ms per frame on one thread, every 20 Hz frame. Degrade by capping window landmarks, never frames.
- Predictions: segments per sequence 30-143 → 0 on the 9 non-moving sequences; 1_19 heading step 16-31° → ≤ 3°; seed-only CP on the 4 oracle sequences 7.7 → ≥ 23.
- EuRoC: the Vio arm stays inside its S3c band on 11/11; OrbSlam goldens unchanged.

**S8. Refiner as a background thread. Two PRs.**
- New module M/refine/, worker pattern of M/loop_closure/worker.rs:1-8: one job in flight, never aborted. `--refined-out` in A/run.rs and A/vio.rs.
- Per keyframe: extract features, match at the lags and cam0-cam1 (guided by the seed pose), then drop the image.
- Solve the trailing 40 s every 10 s, older states fixed: about 144 k observations, 4 iterations, 2.4 s, about 24 % of the core. Full solve when the keyframe count doubles and at the end.
- Budget: ≤ 1 core at lower priority; matching about 90 ms per keyframe at 2 Hz; finalisation after the last frame ≤ 10 % of the recording on 2 cores.
- Degrade order: drop revisit search, then lags 32 and 16, then halve the window-solve rate. Never drop lag 1, cam0-cam1 or IMU factors. Counter `refiner_lag_keyframes` ≤ 20 at the end.
- Predictions: tracker p95 moves ≤ 2 ms with the refiner on; refined CP within 2 of the offline solve on the same packets. Kill: tracker p95 +5 ms.

**S9. Revisits as BA factors.** Candidates from refined-pose proximity plus DBoW (M/loop_closure/place_recognition.rs); verify with rig PnP on both cameras (verification.rs:98 is primary-only today); accepted revisits merge landmarks as reprojection factors, no relative-pose edges. Predictions: +1 to +3 mean; 2_11 +3 to +8; no change on 7 of 9 sequences.

**S10. Low light.** CLAHE before KLT, opt-in. Window 4_11 300-360 s. Baseline tracks-per-frame p10 measured in the same card. Prediction ≥ +30 %. Kill < +10 %.

**S11. Calibration feedback to the tracker (optional, knob).** Refined focal, extrinsics, gyro matrix and `td` feed the tracker at chunk boundaries. EuRoC gate first.

**Moving platform** (Fable's estimate): no mechanism in the plan; expect 0-20; best public non-GPS ≈ 56. Owner amendment 1 adds stage SM.

**Expected outcome** (Fable): S1-S8 aim at 60-75 on the four non-moving categories; 81.1 needs about 87 on those plus Moving near 57.

### Risks
- A wrong scorer convention makes every gate meaningless: S0a and S0b catch it.
- Saved `session.cbor` in P/gateH0 are #180-format; main reads version 2 only (M/mapping/session.rs:12). S1's gate may need new recordings.
- Raw VRS is local only for R_01, R_03, R_11; disk 95 % full (52 GB free).
- Calibration states can absorb drift: focal bound (S4) and factory-rig counter (S6).
- The refiner can steal CPU from the tracker: late frames and p95 counters (S8).
- SLAM Dunk is AGPL: implementers take ideas from this plan and must not read its code.

## Verification
Release only; `CARGO_BUILD_RUSTC_WRAPPER= cargo build --release -j2 -p kornia-slam-app`.
- S0: `cd B/lamaria/repo && B/lamaria/px/.pixi/envs/default/bin/python -m evaluate_wrt_control_points --estimate <file> --cp_json_file B/lamaria/data/<seq>/ground_truth/sparse/<seq>.json --device_calibration_json B/lamaria/data/<seq>/aria_calibrations/<seq>.json --corresponding_sensor imu --output_path <dir>`. Pass: "CP Score" ≥ 95 for 20 Hz pseudo-GT, and equal to the site within 0.1.
- Offline stages: `kornia-slam --config <ron> offline-ba --session <cbor> --trajectory-out <txt> --report <json>`, then the evaluator. Pass: the stage's predictions.
- EuRoC: `PACE=app RUNS=3 CPUS=0,1 BIN=<release binary> R/eval/run.sh <arm> R/presets/main180.ron <out> /home/edgar/data/euroc/<seq>`, then `R/eval/score.py`. Pass: each of the 11 medians inside the C+fix band in notebook euroc-baseline-2026-12-02.md (sum 1.437 m). Default goldens: `cargo test --release -p kornia-slam defaults_reproduce`.
