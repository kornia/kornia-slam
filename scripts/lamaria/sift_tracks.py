"""SIFT track helpers shared by sd_ref/frontend.py, sd_ref/revisit.py and sd_ref/npz_extra_tracks.py."""
import numpy as np
from scipy.spatial.transform import Rotation

ORB_SCALE = 1.2  # session-build's ORB pyramid downscale


def root(d):
    """RootSIFT: L1-normalise each descriptor, then take the element-wise square root."""
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-7)
    return np.sqrt(d).astype(np.float32)


def image_paths(data, seq, ns, camera):
    """The pinhole crop of `camera` within 1 ms of each stamp in ns."""
    cam = f"{data}/{seq}/asl/{seq}/aria/cam{camera}"
    rows = [line.strip().split(",") for line in open(f"{cam}/data.csv") if line[0].isdigit()]
    stamps = np.array([int(r[0]) for r in rows])
    out = []
    for t in ns:
        i = np.argmin(np.abs(stamps - t))
        assert abs(stamps[i] - t) <= 1_000_000, f"cam{camera} has no image at {t}"
        out.append(f"{cam}/data/{rows[i][1]}")
    return out


def orb_level(o):
    """The ORB pyramid level (scale 1.2) of SIFT octave o, so the solve weights both alike."""
    return int(np.clip(np.round(max(o, 0) * np.log(2) / np.log(ORB_SCALE)), 0, 7))


def body_from_cam(cal, c):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(cal[f"cam{c}"]["T_b_s"]["qvec"]).as_matrix()
    t[:3, 3] = cal[f"cam{c}"]["T_b_s"]["tvec"]
    return t


def find(parent, x):
    """Union-find root of x, with path halving."""
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
