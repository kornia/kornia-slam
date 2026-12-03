"""S2a: observation precision of ORB, sub-pixel ORB and KLT at pseudo-GT poses.

Keyframes are the pseudo-GT frames (2.5 Hz, world_from_cam0, exact image stamps).
Each source builds multi-view tracks on cam0 over a window; every track with at
least 3 views is triangulated at the pseudo-GT poses (linear, then Gauss-Newton)
and its reprojection residuals are reported. Pose and calibration error are the
same floor for every source, so the medians compare observation precision.

usage: s2_precision.py DATA_DIR SEQ START_S END_S
"""

import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

LAGS = (1, 2, 4)
MAX_EPI_PX = 2.0


def load(data, seq):
    import json

    cal = json.load(open(f"{data}/{seq}/pinhole_calibrations/{seq}.json"))["cam0"]["params"]
    k = np.array([[cal[0], 0, cal[2]], [0, cal[1], cal[3]], [0, 0, 1]])
    pgt = {}
    for line in open(f"{data}/{seq}/ground_truth/pseudo_dense/{seq}.txt"):
        v = line.split()
        if len(v) == 8:
            t = np.eye(4)
            t[:3, :3] = Rotation.from_quat([float(x) for x in v[4:8]]).as_matrix()
            t[:3, 3] = [float(x) for x in v[1:4]]
            pgt[int(v[0])] = np.linalg.inv(t)  # cam0_from_world
    cam = f"{data}/{seq}/asl/{seq}/aria/cam0"
    stamps = [int(line.split(",")[0]) for line in open(f"{cam}/data.csv") if line[0].isdigit()]
    return k, pgt, cam, stamps


def project(k, cw, x):
    p = cw[:3, :3] @ x + cw[:3, 3]
    return (k @ p)[:2] / p[2], p[2]


def triangulate(k, poses, uvs):
    a = []
    for cw, (u, v) in zip(poses, uvs):
        p = k @ cw[:3]
        a += [u * p[2] - p[0], v * p[2] - p[1]]
    x = np.linalg.svd(np.array(a))[2][-1]
    if abs(x[3]) < 1e-12:
        return None
    x = x[:3] / x[3]
    for _ in range(5):  # Gauss-Newton on pixel error
        jt, r = [], []
        for cw, uv in zip(poses, uvs):
            pc = cw[:3, :3] @ x + cw[:3, 3]
            if pc[2] <= 0.05:
                return None
            f = k[0, 0]
            jp = np.array([[f / pc[2], 0, -f * pc[0] / pc[2] ** 2], [0, f / pc[2], -f * pc[1] / pc[2] ** 2]])
            jt.append(jp @ cw[:3, :3])
            r.append(project(k, cw, x)[0] - uv)
        j, r = np.vstack(jt), np.concatenate(r)
        x = x - np.linalg.lstsq(j, r, rcond=None)[0]
    res = [np.linalg.norm(project(k, cw, x)[0] - uv) for cw, uv in zip(poses, uvs)]
    return res


def fundamental(k, c1w, c2w):
    c21 = c2w @ np.linalg.inv(c1w)
    r, t = c21[:3, :3], c21[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    ki = np.linalg.inv(k)
    return ki.T @ tx @ r @ ki


def epi_dist(f, a, b):
    l = (f @ np.append(a, 1))
    return abs(np.append(b, 1) @ l) / np.hypot(l[0], l[1])


def tracks_from_matches(n_kf, obs, matches):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in matches:
        parent[find(a)] = find(b)
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    out = []
    for g in groups.values():
        frames = [f for f, _ in g]
        if len(g) >= 3 and len(set(frames)) == len(frames):
            out.append([(f, obs[f][i]) for f, i in sorted(g)])
    return out


def orb_tracks(k, kfs, poses, imgs, subpix):
    orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
    obs, des = [], []
    for img in imgs:
        kp, d = orb.detectAndCompute(img, None)
        pts = np.array([p.pt for p in kp], np.float32)
        if subpix and len(pts):
            refined = pts.copy()
            for octave in sorted({p.octave for p in kp}):
                idx = np.array([i for i, p in enumerate(kp) if p.octave == octave])
                w = max(2, int(round(2 * 1.2**octave)))
                sub = pts[idx].reshape(-1, 1, 2).copy()
                cv2.cornerSubPix(img, sub, (w, w), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))
                moved = np.linalg.norm(sub.reshape(-1, 2) - pts[idx], axis=1)
                ok = moved < 1.5 * 1.2**octave
                refined[idx[ok]] = sub.reshape(-1, 2)[ok]
            pts = refined
        obs.append(pts)
        des.append(d)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = []
    for i in range(len(kfs)):
        for lag in LAGS:
            j = i + lag
            if j >= len(kfs) or des[i] is None or des[j] is None:
                continue
            f = fundamental(k, poses[i], poses[j])
            for m in bf.knnMatch(des[i], des[j], k=2):
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
                    a, b = m[0].queryIdx, m[0].trainIdx
                    if epi_dist(f, obs[i][a], obs[j][b]) < MAX_EPI_PX:
                        matches.append(((i, a), (j, b)))
    return tracks_from_matches(len(kfs), obs, matches)


def klt_tracks(k, kfs, stamps, cam, poses):
    idx_of = {t: i for i, t in enumerate(stamps)}
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    out = []
    span = max(LAGS)
    for s in range(0, len(kfs) - span, span):
        a, b = idx_of[kfs[s]], idx_of[kfs[s + span]]
        prev = cv2.imread(f"{cam}/data/{stamps[a]}.png", cv2.IMREAD_GRAYSCALE)
        pts = cv2.goodFeaturesToTrack(prev, 1000, 0.01, 8)
        if pts is None:
            continue
        alive = np.ones(len(pts), bool)
        hist = {s: pts.reshape(-1, 2).copy()}
        kf_pos = {t: s + n for n, t in enumerate(kfs[s : s + span + 1])}
        for fi in range(a + 1, b + 1):
            img = cv2.imread(f"{cam}/data/{stamps[fi]}.png", cv2.IMREAD_GRAYSCALE)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(img, prev, nxt, None, **lk)
            fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
            alive &= (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5)
            pts, prev = nxt, img
            if stamps[fi] in kf_pos:
                hist[kf_pos[stamps[fi]]] = pts.reshape(-1, 2).copy()
        for n in np.nonzero(alive)[0]:
            out.append([(f, hist[f][n]) for f in sorted(hist)])
    return out


def residuals(k, poses, tracks):
    res = []
    for tr in tracks:
        r = triangulate(k, [poses[f] for f, _ in tr], [uv for _, uv in tr])
        if r is not None and max(r) < 8.0:
            res += r
    return np.array(res), len(tracks)


def main():
    data, seq, start, end = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    k, pgt, cam, stamps = load(data, seq)
    t0 = stamps[0]
    sset = set(stamps)
    kfs = [t for t in sorted(pgt) if t in sset and start <= (t - t0) / 1e9 <= end]
    poses = [pgt[t] for t in kfs]
    imgs = [cv2.imread(f"{cam}/data/{t}.png", cv2.IMREAD_GRAYSCALE) for t in kfs]
    print(f"{seq} {start:.0f}-{end:.0f}s keyframes={len(kfs)}")
    for name, tracks in (
        ("orb", orb_tracks(k, kfs, poses, imgs, False)),
        ("orb_subpix", orb_tracks(k, kfs, poses, imgs, True)),
        ("klt", klt_tracks(k, kfs, stamps, cam, poses)),
    ):
        r, n = residuals(k, poses, tracks)
        if len(r) == 0:
            print(f"  {name:11} no tracks")
            continue
        print(
            f"  {name:11} tracks={n:6d} obs={len(r):7d} median_px={np.median(r):.3f} "
            f"p90_px={np.percentile(r, 90):.3f} within3px={100 * np.mean(r < 3):.1f}%"
        )


if __name__ == "__main__":
    main()
