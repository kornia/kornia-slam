# SLAM Dunk reference rebuild (LaMAria)

A rebuild of the SLAM Dunk pipeline for LaMAria, used as the reference that the offline refiner
(`kornia-slam offline-ba`) is judged against. It was written from the SLAM Dunk paper (its §3 and
Table 5) only. No SLAM Dunk code was read: that code is AGPL. It runs on the pinhole crops; the
front end also reads the raw fisheye images (`--raw`), for our refiner only.

| step | script | what it does |
|---|---|---|
| front end | `frontend.py` | RootSIFT tracks over keyframe lags and the stereo pair |
| revisits | `revisit.py` | revisit edges from the seed positions and PnP |
| pose graph | `pgo.py` | pose graph on the seed with the revisit edges |
| BA | `ba.py` | reduced visual-inertial BA in pyceres |
| all | `batch.sh` | front end to BA, then densify and the official CP score, one sequence from a given seed |

`npz_extra_tracks.py` writes a front end's tracks in the `session-build --extra-tracks` format,
so our refiner can be fed the same observations. `../reproduce.sh` does that only with `RAW=1`; on
the crops, `session-build --sift-tracks` matches its own tracks.

Raw fisheye tracks (`RAW=1 ../reproduce.sh <seq>`) need the raw images at the keyframes. Download
the recording's `.vrs`, then `raw_keyframes.py DATA SEQ VRS STAMPS` with the stamps of a crop run's
`pgo.kf.txt`; it needs projectaria_tools. The recording can be deleted afterwards. A sequence holds
one extraction: extracting for the stamps of another seed replaces it, so first let the runs that
need the old one finish their `raw-front` stage, or keep the recording.

Environment variables (`batch.sh` and `../check.sh` stop with a message when a required one is
missing):
- `LAMARIA_DATA`: the LaMAria data root (`<seq>/asl`, `<seq>/ground_truth`, ...).
- `LAMARIA_EVAL`: a cvg/lamaria checkout (MIT), for the official evaluator.
- `LAMARIA_REPO`: the checkout `ba.py` imports `RefinementCallback` from; `batch.sh` defaults it
  to `LAMARIA_EVAL`.
- `LAMARIA_PY`: a Python with `../requirements.txt` (pycolmap, pyceres, the evaluator); runs
  the evaluator, `pgo.py` and `ba.py`.
- `CV2_PY`: a Python with `../requirements-cv2.txt` (OpenCV); runs `frontend.py` and `revisit.py`.
- `SEED` (`batch.sh`): the seed trajectory, world_from_imu at every image.

Outputs default under the repository's `target/` (`SD`, `OUT`).

Tests: `$CV2_PY -I test_sd_ref.py`; `LAMARIA_REPO=... $LAMARIA_PY -I test_ba.py`;
`$LAMARIA_PY -I test_pgo.py`.
