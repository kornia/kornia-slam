"""Round-trip (fb) death hazard of camera 0's own tracks against eccentricity, rotation rate and brightness steps.

usage: fb_rate.py <tracks.txt> <calib.json> <DATA> <seq> [--images DIR]

tracks.txt: a --vio-tracks dump with the death column; calib.json: the run's camera model (pinhole or
aria fisheye, as track_deaths.py). The gyro comes from DATA/seq (handeye_rot.gyro: factory-rectified,
device time) and is split about cam0's optical axis (T_b_s, xyzw) into roll and cross-axis rate, each the
mean over the frame interval that ends at the death or follows the observation.
hazard = fb deaths / own observations (the chance an observed track dies by the round trip on the next frame).
Prints the total, the hazard per theta x roll x cross cell, and two counterfactuals: the total if every
observation had its theta x cross cell's hazard at roll < 10 deg/s (roll), or its theta x roll cell's at
cross < 20 deg/s (cross). With --images DIR (holding cam0/data/<stamp>.jpg), also the hazard at theta < 45
deg by the frame-to-frame |delta log mean intensity| of cam0 (S7 redesign 9, F2-F3).
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from handeye_rot import gyro  # noqa: E402
from theta import theta_fn  # noqa: E402

THETA_DEG = [0, 20, 45, 90]
ROLL_DEG = [10, 25, 50]
CROSS_DEG = [20, 50, 100]
DLOG = [0.01, 0.03, 0.10]

ap = argparse.ArgumentParser()
ap.add_argument("tracks"); ap.add_argument("calib"); ap.add_argument("data"); ap.add_argument("seq")
ap.add_argument("--images")
a = ap.parse_args()

cam = json.load(open(a.calib))["cam0"]
theta = theta_fn(cam)
stamp, u, v, death = [], [], [], []
for line in open(a.tracks):
    if line[0] == "#":
        continue
    f = line.split()
    if f[1] != "0" or f[6] != "1":
        continue
    stamp.append(int(f[0])); u.append(float(f[3])); v.append(float(f[4])); death.append(f[7])
stamp, death = np.array(stamp), np.array(death)
th = np.degrees(theta(np.array(u), np.array(v)))
obs, fb = death == "-", death == "fb"
frames = np.unique(stamp[obs])

# Rates over each frame interval (frames[i], frames[i+1]]; an observation takes the interval after it,
# a death the interval that ends at it.
t_g, w = gyro(a.data, a.seq)
axis = Rotation.from_quat(cam["T_b_s"]["qvec"]).as_matrix()[:, 2]
cum = np.stack([np.concatenate([[0.0], np.cumsum(0.5 * (w[1:, i] + w[:-1, i]) * np.diff(t_g))]) for i in range(3)], axis=1)
at = np.stack([np.interp(frames.astype(float), t_g, cum[:, i]) for i in range(3)], axis=1)
wm = np.diff(at, axis=0) / (np.diff(frames.astype(float))[:, None])
roll_i = wm @ axis
cross_i = np.linalg.norm(wm - roll_i[:, None] * axis, axis=1)
roll_i, cross_i = np.degrees(np.abs(roll_i)), np.degrees(cross_i)
idx = np.searchsorted(frames, stamp)
k_obs = idx  # interval starting at the observation's frame
k_dead = idx - 1  # interval ending at the death's frame
valid = np.where(obs, k_obs < len(wm), (k_dead >= 0) & (k_dead < len(wm)))
k = np.clip(np.where(obs, k_obs, k_dead), 0, len(wm) - 1)
roll, cross = roll_i[k], cross_i[k]
tb, rb, cb = np.digitize(th, THETA_DEG[1:-1]), np.digitize(roll, ROLL_DEG), np.digitize(cross, CROSS_DEG)
obs &= valid
fb &= valid

shape = (len(THETA_DEG) - 1, len(ROLL_DEG) + 1, len(CROSS_DEG) + 1)
n_obs = np.zeros(shape); n_fb = np.zeros(shape)
np.add.at(n_obs, (tb[obs], rb[obs], cb[obs]), 1)
np.add.at(n_fb, (tb[fb], rb[fb], cb[fb]), 1)
haz = np.divide(n_fb, n_obs, out=np.full(shape, np.nan), where=n_obs > 0)
total = n_fb.sum() / n_obs.sum()
print(f"fb_hazard={total:.4f} fb_deaths={int(n_fb.sum())} own_obs={int(n_obs.sum())}")


def counterfactual(ref):
    """Expected fb deaths if each cell took the hazard of its reference cell (kept where that is empty)."""
    h = np.where(np.isnan(ref), haz, ref)
    return np.nansum(n_obs * h) / n_fb.sum() - 1.0


cf_roll = counterfactual(np.broadcast_to(haz[:, :1, :], shape))
cf_cross = counterfactual(np.broadcast_to(haz[:, :, :1], shape))
inside = n_fb[:2].sum() / n_obs[:2].sum()
outside = n_fb[2].sum() / n_obs[2].sum()
print(f"roll_cf={cf_roll * 100:+.1f}% cross_cf={cf_cross * 100:+.1f}% hazard_in45={inside:.4f} hazard_out45={outside:.4f} "
      f"ratio45={outside / inside:.2f}")
rl = ["<10", "10-25", "25-50", "50+"]
cl = ["<20", "20-50", "50-100", "100+"]
for i in range(shape[0]):
    print(f"theta {THETA_DEG[i]}-{THETA_DEG[i + 1]}: cross " + " ".join(cl) + " (obs)")
    for j in range(shape[1]):
        print(f"  roll {rl[j]:>5}: " + " ".join(
            f"{haz[i, j, m]:.3f}({int(n_obs[i, j, m])})" if n_obs[i, j, m] else f"NA({0})" for m in range(shape[2])))

if a.images:
    from PIL import Image

    means = np.array([np.asarray(Image.open(os.path.join(a.images, "cam0", "data", f"{s}.jpg")).convert("L"),
                              dtype=np.float64).mean() for s in frames])
    dlog = np.abs(np.diff(np.log(np.maximum(means, 1e-3))))[k]
    db = np.digitize(dlog, DLOG)
    near = th < 45.0
    line = []
    for b, name in enumerate(["<1%", "1-3%", "3-10%", ">=10%"]):
        no = (obs & near & (db == b)).sum()
        nf = (fb & near & (db == b)).sum()
        line.append(f"{name}:{nf / no:.3f}({no})" if no else f"{name}:NA(0)")
    print("theta<45 fb hazard by |dlog mean|: " + " ".join(line))
