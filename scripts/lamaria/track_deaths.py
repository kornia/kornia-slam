"""Why own tracks die, from a --vio-tracks dump with the death column, and where in the image.

usage: track_deaths.py <tracks.txt> <calib.json>
calib: pinhole_calibrations/<seq>.json (PINHOLE) or aria_calibrations/<seq>.json (fisheye; theta from
its radial polynomial alone). theta = angle of the pixel's ray from the optical axis.
hazard = own deaths at a pixel / own observations at it (the chance an observed track dies on the next frame);
ratio = hazard at theta > 45 deg over hazard at theta <= 45 deg.
"""
import json
import sys
from collections import Counter
import numpy as np

tracks, calib = sys.argv[1], json.load(open(sys.argv[2]))
LIMIT = np.radians(45.0)


def theta_fn(cam):
    p = cam["params"]
    if cam["model"] == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        return lambda u, v: np.arctan(np.hypot((u - cx) / fx, (v - cy) / fy))
    fx, fy, cx, cy, k = p[0], p[1], p[2], p[3], p[4:10]
    t = np.linspace(0.0, 1.7, 4000)
    r = t * (1 + sum(ki * t ** (2 * i + 2) for i, ki in enumerate(k)))
    return lambda u, v: np.interp(np.hypot((u - cx) / fx, (v - cy) / fy), r, t)


thetas = [theta_fn(calib["cam0"]), theta_fn(calib["cam1"])]
stamp, cam, tid, u, v, own, death = [], [], [], [], [], [], []
for line in open(tracks):
    if line[0] == "#":
        continue
    f = line.split()
    stamp.append(int(f[0])); cam.append(int(f[1])); tid.append(int(f[2]))
    u.append(float(f[3])); v.append(float(f[4])); own.append(f[6] == "1"); death.append(f[7])
stamp, cam, tid, u, v, own = map(np.array, (stamp, cam, tid, u, v, own))
death = np.array(death)
theta = np.where(cam == 0, thetas[0](u, v), thetas[1](u, v))
obs, dead = own & (death == "-"), own & (death != "-")

# Observations per own track: one observation and a death row = died on the frame after spawn.
nobs = Counter(tid[obs])
reasons = Counter(death[dead])
n = dead.sum()
print(f"own_tracks={len(nobs)} own_deaths={n} " + " ".join(f"{r}={c} ({c / n * 100:.1f}%)" for r, c in reasons.most_common()))
one = np.fromiter((nobs[t] == 1 for t in tid[dead]), bool, n)
r1 = Counter(death[dead][one])
print(f"one_frame_deaths={one.sum()} ({one.sum() / len(nobs) * 100:.1f}% of own tracks) "
      + " ".join(f"{r}={c} ({c / one.sum() * 100:.1f}%)" for r, c in r1.most_common()))
out_o, out_d = theta[obs] > LIMIT, theta[dead] > LIMIT
h_in = (~out_d).sum() / max((~out_o).sum(), 1)
h_out = out_d.sum() / max(out_o.sum(), 1)
print(f"theta>45: obs_share={out_o.mean() * 100:.1f}% death_share={out_d.mean() * 100:.1f}% "
      f"hazard_in={h_in:.4f} hazard_out={h_out:.4f} ratio={h_out / h_in:.2f} theta_obs_p99={np.degrees(np.percentile(theta[obs], 99)):.1f}deg")
line = []
for r, _ in reasons.most_common():
    d = dead & (death == r)
    hi = (d & (theta <= LIMIT)).sum() / max((~out_o).sum(), 1)
    ho = (d & (theta > LIMIT)).sum() / max(out_o.sum(), 1)
    line.append(f"{r}={ho / hi:.2f}" if hi > 0 else f"{r}=NA")
print("ratio by reason: " + " ".join(line))
edges = np.radians([0, 15, 30, 45, 60, 90])
hb = [((dead & (theta >= a) & (theta < b)).sum() / max((obs & (theta >= a) & (theta < b)).sum(), 1)) for a, b in zip(edges[:-1], edges[1:])]
print("hazard by theta: " + " ".join(f"[{np.degrees(a):.0f},{np.degrees(b):.0f}):{h:.4f}" for a, b, h in zip(edges[:-1], edges[1:], hb)))
