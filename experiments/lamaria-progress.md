# LaMAria progress log

One line per step. The judge is `scripts/lamaria/check.sh` (added in S0); until it exists, the source of each number is named.
Plan: [lamaria-plan.md](lamaria-plan.md). Target: top category mean 81.1 (board, 2026-12-03).

| date | sha | stage | sequence / window | metric | value | verdict |
|---|---|---|---|---|---|---|
| 2026-11-23 | #180 tip 44c5382 | baseline | 11 validation sequences, full length | mean CP score | ≈ 7 | starting point (gateH0, notebook) |
| 2026-12-03 | b741bfd | baseline | – | LaMAria on main | never run | – |
| 2026-12-03 | – | Stage −1 | plugins | always-on plugin tokens | 21 245 → 10 925 (69 → 28 enabled) | as predicted (≥ halved) |
| 2026-12-03 | – | S0a | 11 sequences with pseudo-GT, full | CP score of pseudo-GT as `cam0` / as `imu` | 100.0 on 11/11 / 66.5-86.2 | as predicted (≥ 95). Pseudo-GT is **world_from_cam0**; the old "ceiling" 66-85 and R_11 "pipeline works 72.87" read it in the wrong frame |
| 2026-12-03 | – | S0c | #180 online (11 seq) and offline exports (3 seq) | CPs with < 2 posed views | 0 (one on 5_12) | missed (predicted ≥ 10 % on 4_10/4_11): missing poses are not why the scores are low; pose accuracy is |
| 2026-12-03 | a277200 | S0 check.sh self-test | 1_19 full and 500-660 s | pseudo-GT converted to world_from_imu (`pgt_to_imu.py`) | 100.0 / 100.0 | judge validated |
| 2026-12-03 | b741bfd (md5 743d3e8c) | baseline | 1_19 500-660 s | main shipped rig preset | no pose in 3201 frames | stereo bootstrap needs ≥ 50 overlap points, gets 1-12 (pinhole crops barely overlap) |
| 2026-12-03 | b741bfd (md5 743d3e8c) | baseline | 1_19 500-660 s | + `min_cold_start_points: 20` / `8` | CP 42.5 / 39.8; frames without pose 473 / 315; wall 405 / 416 s | first scored main runs; 2.5x slower than real time on the rig |
