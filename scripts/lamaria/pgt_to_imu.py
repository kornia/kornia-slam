"""LaMAria pseudo-GT is world_from_cam0 (it scores 100 with --corresponding_sensor cam0 and
67-86 with imu on all 11 sequences that have it). Write it as world_from_imu, our layout:
world_from_imu = world_from_cam0 * inverse(imu_from_cam0), T_b_s qvec is xyzw.

usage: pgt_to_imu.py PGT_TXT CALIB_JSON OUT_TXT
"""

import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

pgt, calib, out = sys.argv[1:]
c = json.load(open(calib))["cam0"]["T_b_s"]
imu_from_cam0 = np.eye(4)
imu_from_cam0[:3, :3] = Rotation.from_quat(c["qvec"]).as_matrix()
imu_from_cam0[:3, 3] = c["tvec"]
cam0_from_imu = np.linalg.inv(imu_from_cam0)
with open(out, "w") as f:
    for line in open(pgt):
        v = line.split()
        if len(v) != 8:
            continue
        w = np.eye(4)
        w[:3, :3] = Rotation.from_quat([float(x) for x in v[4:8]]).as_matrix()
        w[:3, 3] = [float(x) for x in v[1:4]]
        p = w @ cam0_from_imu
        q = Rotation.from_matrix(p[:3, :3]).as_quat()
        f.write(f"{v[0]} {p[0,3]:.9f} {p[1,3]:.9f} {p[2,3]:.9f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f}\n")
