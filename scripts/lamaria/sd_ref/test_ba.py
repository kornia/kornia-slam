"""LAMARIA_REPO=<cvg/lamaria> $LAMARIA_PY -I scripts/lamaria/sd_ref/test_ba.py (pyceres and pycolmap, no cv2)."""
import os
import sys
import unittest

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ba  # noqa: E402

PINHOLE = [[241.6, 241.6, 382.4, 286.5], [241.3, 241.3, 380.4, 284.1]]  # an Aria-like pinhole crop pair, rounded
G_W = np.array([0.0, 0.0, -ba.G])


def body_from_cam(q, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_quat(q).as_matrix(), t
    return m


CAMS = np.array([body_from_cam([0.787, 0.084, -0.054, 0.609], [0.017, -0.109, 0.077]),
                 body_from_cam([0.997, 0.013, -0.076, 0.003], [-0.002, -0.0002, 0.0])])


def position(t):
    return np.array([1.2 * t, 0.8 * np.sin(0.5 * t), 1.5 + 0.05 * np.sin(2 * t)])


def rotation(t):
    # forward-looking cameras: the body turns with the walk, and nods and rolls a little
    return Rotation.from_euler("zyx", [0.2 * t + 0.4 * np.sin(0.3 * t), 0.1 * np.sin(1.1 * t), 0.05 * np.cos(0.7 * t)])


def imu_rows(t0, t1, rate=1000.0, h=1e-4):
    rows = []
    for t in np.arange(t0, t1 + 0.5 / rate, 1 / rate):
        acc_w = (position(t + h) - 2 * position(t) + position(t - h)) / h**2
        gyro = (rotation(t - h / 2).inv() * rotation(t + h / 2)).as_rotvec() / h
        rows.append([t, *gyro, *rotation(t).inv().apply(acc_w - G_W)])
    return np.array(rows)


class Scene:
    def __init__(self, n=21, dt=0.6, n_points=300, seed=0):
        self.params, name, (w, h) = PINHOLE, "PINHOLE", (758, 572)
        rng = np.random.default_rng(seed)
        self.ns = (np.arange(n) * dt * 1e9).astype(np.int64) + 10**9
        ts = self.ns * 1e-9
        self.truth = np.array([body_from_cam(rotation(t).as_quat(), position(t)) for t in ts])
        self.points = np.c_[rng.uniform(-5, 30, n_points), rng.uniform(-12, 12, n_points), rng.uniform(-1, 5, n_points)]
        cams = [pycolmap.Camera(model=name, width=w, height=h, params=p) for p in self.params]
        kf, cam, px, bear, obs_track, obs_kp = [], [], [], [], [], []
        for j, x in enumerate(self.points):
            for k, m in enumerate(self.truth):
                for c in range(2):
                    xc = np.linalg.inv(m @ CAMS[c]) @ np.r_[x, 1]
                    if xc[2] < 0.5 * np.linalg.norm(xc[:3]):
                        continue
                    uv = cams[c].img_from_cam(xc[None, :3])[0]
                    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
                        continue
                    obs_track.append(j)
                    obs_kp.append(len(kf))
                    kf.append(k), cam.append(c), px.append(uv), bear.append(xc[:3] / np.linalg.norm(xc[:3]))
        self.tracks = (np.array(kf), np.array(cam), np.array(px), np.array(bear), np.full(len(kf), 2.0),
                       np.array(obs_track), np.array(obs_kp))
        self.imu = imu_rows(ts[0] - 0.1, ts[-1] + 0.1)

    def graph(self, world_from, cams=CAMS):
        return ba.Graph(self.ns, world_from, self.tracks, cams, self.params, self.imu)


def imu_whitened(g):
    out = []
    for i, m in enumerate(g.pre):
        cost = pycolmap.PreintegratedImuMeasurementCost(m)
        blocks = [g.imu_from_rig.rotation.quat, g.imu_from_rig.translation, g.log_scale, g.gravity,
                  g.pose[i].rotation.quat, g.pose[i].translation, g.state[i].data,
                  g.pose[i + 1].rotation.quat, g.pose[i + 1].translation, g.state[i + 1].data]
        out.append(cost.evaluate(*[np.array(b, float) for b in blocks])[0].ravel())
    return np.array(out)


class Conventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()

    def test_truth_has_zero_reprojection(self):
        g = self.scene.graph(self.scene.truth)
        self.assertGreater(sum(len(o) for o in g.obs), 1000)
        self.assertGreater(sum((g.kp_cam[o] == 1).sum() for o in g.obs), 50)  # cam1 rows test cam_from_rig order
        self.assertLess(np.concatenate(g.residuals()).max(), 1e-3)

    def test_truth_fits_the_imu_factor(self):
        g = self.scene.graph(self.scene.truth)
        np.testing.assert_allclose(g.gravity, [0, 0, -1], atol=0.05)
        g.gravity[:] = [0, 0, -1]
        for k, s in enumerate(g.state):  # exact velocities: the seed's finite differences are 0.6 s wide
            t, h = self.scene.ns[k] * 1e-9, 1e-5
            s.set_velocity((position(t + h) - position(t - h)) / (2 * h))
        r = imu_whitened(g)
        # 1 kHz synthetic samples: the integration error stays well under one sigma
        self.assertLess(np.abs(r).max(), 0.5)
        g.gravity[:] = [0, 0, 1]
        self.assertGreater(np.abs(imu_whitened(g)).max(), 100)

    def test_solve_absorbs_a_cam0_rotation_error(self):
        # a factory cam0 extrinsic can sit a fraction of a degree off the gyro
        cams = CAMS.copy()
        cams[0, :3, :3] = Rotation.from_euler("xy", [0.45, 0.27], degrees=True).as_matrix() @ cams[0, :3, :3]
        g = self.scene.graph(self.scene.truth, cams)
        ba.run_passes(g, 1, [], lambda s: None)
        err = np.linalg.norm(g.world_from()[:, :3, 3] - self.scene.truth[:, :3, 3], axis=1)
        turn = Rotation.from_matrix(ba.mat(g.cam[0].rotation.quat, g.cam[0].translation)[:3, :3]
                                    @ CAMS[0, :3, :3]).magnitude()  # cam0_from_body x body_from_cam0 (truth)
        self.assertLess(np.degrees(turn), 0.05)
        self.assertLess(err.max(), 0.02)


class Outliers(unittest.TestCase):
    def test_drop_above_keeps_the_removed_for_recovery(self):
        scene = Scene(n=11)
        g = scene.graph(scene.truth)
        n = sum(len(o) for o in g.obs)
        g.kp_px[g.obs[0][0]] += 20.0
        drop, alive = g.drop_above(10.0)
        self.assertEqual(drop, 1)
        self.assertEqual(sum(len(o) for o in g.obs) + sum(len(r) for r in g.removed), n)
        self.assertEqual(len(g.obs), alive)


class Pinhole(unittest.TestCase):
    def test_solve_returns_to_truth_and_focal(self):
        scene = Scene()
        self.assertLess(np.concatenate(scene.graph(scene.truth).residuals()).max(), 1e-3)
        rng = np.random.default_rng(1)
        seed = scene.truth.copy()
        for m in seed[1:]:
            m[:3, 3] += rng.normal(0, 0.02, 3)
            m[:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.003, 3)).as_matrix() @ m[:3, :3]
        g = scene.graph(seed)
        g.params[0][0] += 0.3  # the solve has to pull fx back, cx and cy stay held
        ba.run_passes(g, 3, [], lambda s: None)
        err = np.linalg.norm(g.world_from()[:, :3, 3] - scene.truth[:, :3, 3], axis=1)
        self.assertLess(err.max(), 0.01)
        self.assertLess(abs(g.params[0][0] - PINHOLE[0][0]), 0.1)
        np.testing.assert_array_equal(g.params[0][2:], PINHOLE[0][2:])


class Rectification(unittest.TestCase):
    def test_inverts_the_factory_model(self):
        rng = np.random.default_rng(2)
        t = np.arange(0, 1, 1e-3)
        gyro, acc = np.c_[np.sin(t), t, 0 * t + 0.3], np.c_[2 * t, 1 - t, 0 * t + 9.8]
        m = [np.eye(3) + rng.normal(0, 3e-3, (3, 3)) for _ in range(2)]
        b = [rng.normal(0, 0.2, 3) for _ in range(2)]
        lead = 0.002  # accel sampled 2 ms after the gyro: the raw accel row at t reads the signal at t - 2 ms
        raw = np.c_[t, gyro @ m[0].T + b[0], np.c_[2 * (t - lead), 1 - (t - lead), 0 * t + 9.8] @ m[1].T + b[1]]
        factory = {"ImuCalibrations": [{"Label": "imu-right",
                   "Gyroscope": {"Bias": {"Offset": b[0].tolist()}, "Model": {"RectificationMatrix": m[0].tolist()},
                                 "TimeOffsetSec_Device_Gyro": 0.004},
                   "Accelerometer": {"Bias": {"Offset": b[1].tolist()}, "Model": {"RectificationMatrix": m[1].tolist()},
                                     "TimeOffsetSec_Device_Accel": 0.004 + lead}}]}
        out = ba.rectify(raw, factory)
        np.testing.assert_allclose(out[:, 0], t - 0.004)
        np.testing.assert_allclose(out[:, 1:4], gyro, atol=1e-12)
        np.testing.assert_allclose(out[:-3, 4:7], acc[:-3], atol=1e-9)  # the last rows clamp at the end


if __name__ == "__main__":
    unittest.main()
