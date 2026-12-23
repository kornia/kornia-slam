"""SIFT track helpers shared by sd_ref/frontend.py, sd_ref/revisit.py and sd_ref/npz_extra_tracks.py."""
import numpy as np
from scipy.spatial.transform import Rotation

ORB_SCALE = 1.2  # session-build's ORB pyramid downscale


def root(d):
    """RootSIFT: L1-normalise each descriptor, then take the element-wise square root."""
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-7)
    return np.sqrt(d).astype(np.float32)


def image_paths(data, seq, ns, camera, folder="asl"):
    """The image of `camera` within 1 ms of each stamp in ns: `asl` the pinhole crops, `asl_raw` the fisheye images."""
    cam = f"{data}/{seq}/{folder}/{seq}/aria/cam{camera}"
    rows = [line.strip().split(",") for line in open(f"{cam}/data.csv") if line[0].isdigit()]
    stamps = np.array([int(r[0]) for r in rows])
    out = []
    for t in ns:
        i = np.argmin(np.abs(stamps - t))
        assert abs(stamps[i] - t) <= 1_000_000, f"cam{camera} has no image at {t}"
        out.append(f"{cam}/data/{rows[i][1]}")
    return out


class Fisheye624:
    """Aria FISHEYE624 (projectaria FisheyeRadTanThinPrism): params f f cu cv k0..k5 p0 p1 s0..s3."""

    def __init__(self, params):
        p = np.asarray(params, float)
        self.f, self.c, self.k, self.p, self.s = p[0], p[2:4], p[4:10], p[10:12], p[12:16]

    def _tangential(self, xr):
        r2 = (xr**2).sum(1)
        uv = xr + 2 * (xr @ self.p)[:, None] * xr + r2[:, None] * self.p
        return uv + np.c_[self.s[0] * r2 + self.s[1] * r2**2, self.s[2] * r2 + self.s[3] * r2**2]

    def _radial(self, th):
        return th * (1 + sum(k * th ** (2 * i + 2) for i, k in enumerate(self.k)))

    def project(self, xyz):
        ab = xyz[:, :2] / xyz[:, 2:3]
        r = np.linalg.norm(ab, axis=1)
        scale = np.where(r > 1e-9, self._radial(np.arctan(r)) / np.maximum(r, 1e-9), 1.0)
        return self.f * self._tangential(ab * scale[:, None]) + self.c

    def unproject(self, px, iters=20):
        """Unit bearings: Newton on the tangential / thin-prism part, then on the radial polynomial. NaN for a
        pixel outside the image of the front hemisphere, or where either part has no solution."""
        uv = (px - self.c) / self.f
        xr = uv.copy()
        for _ in range(iters):
            e, h = self._tangential(xr) - uv, 1e-7
            jx = (self._tangential(xr + [h, 0]) - self._tangential(xr)) / h
            jy = (self._tangential(xr + [0, h]) - self._tangential(xr)) / h
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            xr -= np.c_[jy[:, 1] * e[:, 0] - jy[:, 0] * e[:, 1], -jx[:, 1] * e[:, 0] + jx[:, 0] * e[:, 1]] / det[:, None]
        rd = np.linalg.norm(xr, axis=1)
        th = rd.copy()
        for _ in range(iters):
            h = 1e-7
            th -= (self._radial(th) - rd) / ((self._radial(th + h) - self._radial(th)) / h)
        solved = (rd <= self._radial(np.pi / 2)) & (np.abs(self._radial(th) - rd) < 1e-6)
        solved &= np.linalg.norm(self._tangential(xr) - uv, axis=1) < 1e-6
        th = np.where(solved, th, np.nan)
        d = xr / np.maximum(rd, 1e-12)[:, None]
        return np.c_[d * np.sin(th)[:, None], np.cos(th)]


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
