"""Angle of a pixel's ray from the optical axis, for a LaMAria pinhole or aria fisheye calibration."""
import numpy as np


def theta_fn(cam):
    p = cam["params"]
    if cam["model"] == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        return lambda u, v: np.arctan(np.hypot((u - cx) / fx, (v - cy) / fy))
    fx, fy, cx, cy, k = p[0], p[1], p[2], p[3], p[4:10]
    t = np.linspace(0.0, 1.7, 4000)
    r = t * (1 + sum(ki * t ** (2 * i + 2) for i, ki in enumerate(k)))
    return lambda u, v: np.interp(np.hypot((u - cx) / fx, (v - cy) / fy), r, t)
