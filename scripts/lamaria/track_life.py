"""Track life from a --vio-tracks dump: own tracks only (a link row repeats the own id).

usage: track_life.py <tracks.txt> <states.txt>
life = last stamp - first stamp of the own track (s); kf_obs = keyframes the own track is seen in
(keyframe column of --vio-states, 3rd from last, joined by stamp).
"""
import sys
import numpy as np

tracks, states = sys.argv[1], sys.argv[2]
# Observation rows only: a death row (8th column not "-") repeats the track's last pixel.
rows = (l for l in open(tracks) if l[0] != "#" and l.split()[7:8] in ([], ["-"]))
a = np.loadtxt(rows, dtype=np.int64, usecols=(0, 1, 2, 5, 6))
stamp, cam, tid, lm, own = a.T
kf_stamps = set()
for line in open(states):
    if line[0] == "#":
        continue
    f = line.split()
    if f[-3] == "1":
        kf_stamps.add(int(f[0]))
o = own == 1
s, t, l, c = stamp[o], tid[o], lm[o], cam[o]
order = np.lexsort((s, t))
s, t, l, c = s[order], t[order], l[order], c[order]
starts = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
ends = np.r_[starts[1:], len(t)]
life = (s[ends - 1] - s[starts]) / 1e9
nobs = ends - starts
iskf = np.fromiter((x in kf_stamps for x in s), bool, len(s))
kf_obs = np.add.reduceat(iskf.astype(int), starts)
lm_any = np.maximum.reduceat(l, starts)
dt = np.median(np.diff(np.unique(stamp))) / 1e9
first_cam = c[starts]
def q(x, p): return float(np.percentile(x, p))
print(f"tracks={len(starts)} frames={len(np.unique(stamp))} dt={dt:.3f}s keyframes={len(kf_stamps)} "
      f"own_rows={o.sum()} link_rows={(~o).sum()} cam1_tracks={(first_cam == 1).sum()}")
print(f"life mean={life.mean():.3f} median={np.median(life):.3f} p90={q(life, 90):.3f} p99={q(life, 99):.3f} "
      f"share>=2s={(life >= 2).mean() * 100:.2f}% share>=1s={(life >= 1).mean() * 100:.1f}% single_frame={(nobs == 1).mean() * 100:.1f}%")
w = lm_any == 1
print(f"with_landmark: tracks={w.sum()} ({w.mean() * 100:.1f}%) life mean={life[w].mean():.3f} median={np.median(life[w]):.3f} "
      f"p90={q(life[w], 90):.3f} share>=2s={(life[w] >= 2).mean() * 100:.2f}%")
print(f"kf_obs per track: mean={kf_obs.mean():.2f} median={np.median(kf_obs):.0f} p90={q(kf_obs, 90):.0f} "
      f">=2:{(kf_obs >= 2).mean() * 100:.1f}% >=5:{(kf_obs >= 5).mean() * 100:.1f}%; "
      f"with_landmark mean={kf_obs[w].mean():.2f} >=2:{(kf_obs[w] >= 2).mean() * 100:.1f}% >=5:{(kf_obs[w] >= 5).mean() * 100:.1f}%")
edges = [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 1e9]
h, _ = np.histogram(life, bins=edges)
print("hist life(s): " + " ".join(f"[{edges[i]:g},{edges[i + 1]:g}):{h[i] / len(life) * 100:.1f}%" for i in range(len(h))))
