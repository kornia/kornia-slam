"""A rebuild front's tracks (FRONT.tracks.npz, frontend.py) as `session-build --extra-tracks`.

usage: npz_extra_tracks.py DATA SEQ FRONT OUT

Every observation of every track, `track timestamp_ns camera u v octave` per line. The stored
bearings go through the pinhole_calibrations K; the front's rig must equal the pinhole T_b_s
(checked here). The octave is the ORB level (scale 1.2) of the SIFT octave, recovered from the
keypoint size (OpenCV: size = 1.6 * 2^(octave + layer / 3) with the upsampled base, so
octave = floor(log2(size / 1.6))).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sift_tracks import body_from_cam, orb_level


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "seq", "front", "out"):
        ap.add_argument(name)
    args = ap.parse_args()
    z = np.load(f"{args.front}.tracks.npz")
    cal = json.load(open(f"{args.data}/{args.seq}/pinhole_calibrations/{args.seq}.json"))
    rig = max(np.abs(body_from_cam(cal, c) - z["cam_from"][c]).max() for c in range(2))
    assert rig < 1e-9, f"pinhole T_b_s differs from the front's by {rig}"
    kp = z["obs_kp"]
    cam, bear = z["kp_cam"][kp], z["kp_bear"][kp]
    f = np.array([cal[f"cam{c}"]["params"][:2] for c in range(2)])[cam]
    c0 = np.array([cal[f"cam{c}"]["params"][2:4] for c in range(2)])[cam]
    px = bear[:, :2] / bear[:, 2:3] * f + c0
    size = np.array([(cal[f"cam{c}"]["resolution"]["width"], cal[f"cam{c}"]["resolution"]["height"])
                     for c in range(2)])[cam]
    outside = int(((px < 0) | (px > size - 1)).any(1).sum())
    level = [orb_level(int(np.floor(np.log2(s / 1.6)))) for s in z["kp_size"][kp]]
    ns = z["kf_ns"][z["kp_kf"][kp]]
    with open(args.out, "w") as fh:
        for t, n, c, (u, v), lv in zip(z["obs_track"], ns, cam, px, level):
            fh.write(f"{t} {n} {c} {u:.4f} {v:.4f} {lv}\n")
    print(f"[npz_extra_tracks] tracks={len(set(z['obs_track'].tolist()))} observations={len(kp)} "
          f"outside_crop={outside} rig_diff={rig:.1e} levels={np.bincount(level).tolist()} -> {args.out}")


if __name__ == "__main__":
    main()
