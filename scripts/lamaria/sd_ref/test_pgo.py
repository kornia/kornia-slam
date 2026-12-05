"""$PX -I scripts/lamaria/sd_ref/test_pgo.py (the pixi env: pyceres and pycolmap, no cv2)."""
import os
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pgo  # noqa: E402


def pose(yaw, x, y):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    m[:3, 3] = [x, y, 0.0]
    return m


class PoseGraph(unittest.TestCase):
    def setUp(self):
        # a 20 m square walked once at 0.6 s keyframes, 1 m per step; the seed's yaw drifts 0.03 deg a step
        # and its scale is 3 % long
        self.ns = np.arange(80) * 600_000_000
        truth, seed, yaw, drift = [], [], 0.0, 0.0
        p, q = np.zeros(2), np.zeros(2)
        for k in range(80):
            if k and k % 20 == 0:
                yaw += np.pi / 2
            truth.append(pose(yaw, *p))
            seed.append(pose(yaw + drift, *q))
            p = p + [np.cos(yaw), np.sin(yaw)]
            q = q + 1.03 * np.array([np.cos(yaw + drift), np.sin(yaw + drift)])
            drift += np.deg2rad(0.03)
        self.truth, self.seed = np.array(truth), np.array(seed)

    def test_no_edges_keeps_the_seed(self):
        out, _ = pgo.solve(self.ns, self.seed, [])
        np.testing.assert_allclose(out, self.seed, atol=1e-6)

    def test_revisit_edges_pull_toward_truth(self):
        edges = [(k - 40, k, np.linalg.inv(self.truth[k - 40]) @ self.truth[k]) for k in range(40, 80)]
        out, _ = pgo.solve(self.ns, self.seed, edges)
        err = lambda m: np.linalg.norm(m[:, :3, 3] - self.truth[:, :3, 3], axis=1).mean()
        # 0.42 -> 0.28 m: the seed odometry (sigma_t 2 % of a step) still holds part of the 3 % scale error
        self.assertGreater(err(self.seed), 0.4)
        self.assertLess(err(out), 0.75 * err(self.seed))

if __name__ == "__main__":
    unittest.main()
