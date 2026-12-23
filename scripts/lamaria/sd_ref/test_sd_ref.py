"""$CV2_PY -I scripts/lamaria/sd_ref/test_sd_ref.py (numpy, plus cv2 where a test needs it)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class Frontend(unittest.TestCase):
    def test_keyframes_every_0p6s_or_t_over_1500(self):
        import numpy as np
        import frontend
        stamps = [10**9 + i * 50_000_000 for i in range(200)]  # 20 Hz, 10 s
        ns, gap = frontend.keyframes(stamps, stamps[0], 0.0, 5.0)
        self.assertEqual(gap, 0.6)
        self.assertEqual(list(np.diff(ns))[:3], [600_000_000] * 3)
        self.assertEqual((ns[0], len(ns)), (stamps[0], 9))  # 0, 0.6, ..., 4.8

    def test_mutual_ratio_and_gate(self):
        import numpy as np
        import frontend
        a = np.eye(4, 128, dtype=np.float32)
        b = a.copy()
        b[3] = b[2]  # a[2] and a[3] each have two equal nearest: the ratio test drops both
        m = frontend.mutual(a, b)
        self.assertEqual(m.tolist(), [[0, 0], [1, 1]])

    def test_pinhole_bearing_reprojects(self):
        import numpy as np
        import frontend
        m = frontend.Pinhole([241.6, 241.6, 382.4, 286.5])
        px = np.array([[382.4, 286.5], [10.0, 560.0]])
        b = m.unproject(px)
        np.testing.assert_allclose(np.linalg.norm(b, axis=1), 1.0)
        np.testing.assert_allclose(b[0], [0, 0, 1])
        np.testing.assert_allclose(241.6 * b[:, :2] / b[:, 2:] + [382.4, 286.5], px)

    def test_fisheye624_projects_and_unprojects_wide_rays(self):
        import numpy as np
        import frontend
        m = frontend.Fisheye624([241.6, 241.6, 322.9, 240.4, -0.025, 0.096, -0.063, 0.006, 0.003, -0.0007,
                                 0.0005, -0.0003, 0.0004, -0.0001, 0.0002, -0.0001])
        angle = np.deg2rad([0.0, 30.0, 60.0, 80.0])
        b = np.c_[np.sin(angle) * 0.6, np.sin(angle) * 0.8, np.cos(angle)]
        np.testing.assert_allclose(m.project(b)[0], [322.9, 240.4])
        np.testing.assert_allclose(m.unproject(m.project(b)), b, atol=1e-9)

    def test_triangulate_two_rays(self):
        import numpy as np
        import frontend
        x = np.array([1.0, 2.0, 5.0])
        o = np.array([[0.0, 0, 0], [0.5, 0, 0]])
        d = (x - o) / np.linalg.norm(x - o, axis=1)[:, None]
        np.testing.assert_allclose(frontend.triangulate(o, d), x, atol=1e-9)

    def test_fisheye624_has_no_bearing_outside_its_field(self):
        import numpy as np
        import frontend
        m = frontend.Fisheye624([241.6, 241.6, 322.9, 240.4, -0.025, 0.096, -0.063, 0.006, 0.003, -0.0007,
                                 0.0005, -0.0003, 0.0004, -0.0001, 0.0002, -0.0001])
        u, v = np.meshgrid(np.arange(0, 640, 8.0), np.arange(0, 480, 8.0))
        px = np.c_[u.ravel(), v.ravel()]
        b = m.unproject(px)
        inside = np.isfinite(b).all(1)
        self.assertTrue(inside[np.linalg.norm(px - m.c, axis=1) < 300].all())
        self.assertFalse(inside[np.linalg.norm(px - m.c, axis=1) > 380].any())
        kept = b[:, 2] > frontend.MIN_Z
        np.testing.assert_allclose(m.project(b[kept]), px[kept], atol=1e-3)

    def test_fisheye624_has_no_bearing_where_the_tangential_part_has_no_solution(self):
        import numpy as np
        import frontend
        m = frontend.Fisheye624([241.6, 241.6, 322.9, 240.4, 0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0])
        u, v = np.meshgrid(np.arange(0, 640, 8.0), np.arange(0, 480, 8.0))
        px = np.c_[u.ravel(), v.ravel()]
        kept = m.unproject(px)[:, 2] > frontend.MIN_Z
        self.assertTrue(0 < kept.sum() < len(px))
        np.testing.assert_allclose(m.project(m.unproject(px[kept])), px[kept], atol=1e-3)

    def test_raw_needs_the_focal_of_the_crops(self):
        import frontend
        cal = lambda f: {f"cam{c}": {"params": [f, f, 320.0, 240.0]} for c in range(2)}
        frontend.check_same_focal(cal(241.6), cal(241.6))
        with self.assertRaisesRegex(AssertionError, "cam0: raw focal"):
            frontend.check_same_focal(cal(241.6), cal(400.0))


class RawKeyframes(unittest.TestCase):
    """raw_keyframes.py on a stand-in recording: projectaria_tools and Pillow are replaced."""

    PARAMS = [241.6, 320.0, 240.0]  # f cu cv, as the recording gives them

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = tmp.name
        os.makedirs(f"{self.data}/s/aria_calibrations")
        with open(f"{self.data}/s/aria_calibrations/s.json", "w") as f:
            json.dump({f"cam{c}": {"params": [241.6] + self.PARAMS} for c in range(2)}, f)
        self.stamps = f"{self.data}/stamps.txt"
        with open(self.stamps, "w") as f:
            f.write("# ns\n1000000000 0 0 0\n2000000000 0 0 0\n")

    def index(self, c):
        path = f"{self.data}/s/asl_raw/s/aria/cam{c}/data.csv"
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return f.read()

    def extract(self, dt=0, cam1_params=None, fail_save=None):
        """Images `dt` ns late; saving the image number `fail_save` (from 0) fails."""
        import raw_keyframes
        saved = []

        class Image:
            def save(self, path, **_):
                if len(saved) == fail_save:
                    raise OSError("disk full")
                saved.append(path)
                open(path, "w").close()

        params = {"camera-slam-left": self.PARAMS, "camera-slam-right": cam1_params or self.PARAMS}
        camera = lambda label: types.SimpleNamespace(get_projection_params=lambda: params[label])
        recording = types.SimpleNamespace(
            get_device_calibration=lambda: types.SimpleNamespace(get_camera_calib=camera),
            get_image_data_by_time_ns=lambda stream, t, domain, query: (
                types.SimpleNamespace(to_numpy_array=lambda: None), types.SimpleNamespace(capture_timestamp_ns=t + dt)))
        core = types.ModuleType("projectaria_tools.core")
        core.data_provider = types.SimpleNamespace(create_vrs_data_provider=lambda path: recording)
        modules = {
            "PIL": types.SimpleNamespace(Image=types.SimpleNamespace(fromarray=lambda a: Image())),
            "projectaria_tools": types.ModuleType("projectaria_tools"), "projectaria_tools.core": core,
            "projectaria_tools.core.sensor_data": types.SimpleNamespace(TimeDomain=mock.Mock(), TimeQueryOptions=mock.Mock()),
            "projectaria_tools.core.stream_id": types.SimpleNamespace(StreamId=str)}
        argv = ["raw_keyframes.py", self.data, "s", "s.vrs", self.stamps]
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()):
            raw_keyframes.main()

    def test_both_indexes_are_written_with_the_images(self):
        self.extract(dt=1_000_000)  # the largest gap allowed
        rows = "1000000000,1000000000.png\n2000000000,2000000000.png\n"
        self.assertEqual([self.index(0), self.index(1)], [rows, rows])
        cam1 = f"{self.data}/s/asl_raw/s/aria/cam1"
        self.assertEqual(sorted(os.listdir(cam1)), ["data", "data.csv"])
        self.assertEqual(sorted(os.listdir(f"{cam1}/data")), ["1000000000.png", "2000000000.png"])

    def test_another_calibration_keeps_the_finished_images(self):
        self.extract()
        before = [self.index(0), self.index(1)]
        with self.assertRaisesRegex(AssertionError, "cam1 calibration differs"):
            self.extract(cam1_params=[250.0, 320.0, 240.0])
        self.assertEqual([self.index(0), self.index(1)], before)

    def test_a_failed_extraction_leaves_no_index(self):
        for failure, error in (({"dt": 1_000_001}, AssertionError), ({"fail_save": 3}, OSError)):
            with self.subTest(failure):
                self.extract()
                with self.assertRaises(error):
                    self.extract(**failure)
                self.assertEqual([self.index(0), self.index(1)], [None, None])

    def test_an_interrupted_index_write_leaves_no_index(self):
        import raw_keyframes
        self.extract()
        with mock.patch.object(raw_keyframes.os, "replace", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.extract()
        self.assertEqual([self.index(0), self.index(1)], [None, None])


class Revisit(unittest.TestCase):
    def test_candidates_earlier_band_bins(self):
        import numpy as np
        import revisit
        t = np.arange(0, 100.0, 1.0)
        p = np.zeros((100, 3))
        p[:, 0] = np.where(t < 50, 0.0, 10.0) + 0.01 * t
        pairs = revisit.candidates(t, p, 5.0, 25.0)
        self.assertTrue(all(t[a] - t[b] > 30 and a > b for a, b in pairs))
        per_a = {}
        for a, b in pairs:
            per_a.setdefault(a, []).append(b)
        # a = 99 sees b in [0, 50): bins 0-19, 20-39, 40-49 -> 3 candidates, one per bin
        self.assertEqual(len(per_a[99]), 3)
        self.assertEqual(len({int(t[b] // 20) for b in per_a[99]}), 3)

    def test_verify_recovers_body_b_from_a(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        import revisit
        rng = np.random.default_rng(0)
        cam_from = np.stack([np.eye(4), np.eye(4)])
        cam_from[0][:3, :3] = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
        cam_from[0][:3, 3] = [0.05, -0.1, 0.07]  # body_from_cam0
        rb, pb = Rotation.from_rotvec([0.0, 0.0, 0.5]), np.array([3.0, 1.0, 0.0])
        b_from_a = np.eye(4)
        b_from_a[:3, :3] = Rotation.from_rotvec([0.05, 0.1, -0.2]).as_matrix()
        b_from_a[:3, 3] = [1.0, -0.5, 0.2]
        ca = b_from_a @ cam_from[0]  # b body from a's cam0
        xc = np.c_[rng.uniform(-2, 2, (60, 2)), rng.uniform(3, 8, 60)]  # in a's cam0
        xb = xc @ ca[:3, :3].T + ca[:3, 3]
        desc = rng.random((60, 128)).astype(np.float32)

        class Fake:
            pass
        f = Fake()
        f.cam_from = cam_from
        f.landmarks_at = lambda b: (rb.apply(xb) + pb, desc)
        f.keypoints = lambda a, c: ((xc / np.linalg.norm(xc, axis=1)[:, None], desc) if c == 0
                                    else (np.zeros((0, 3)), np.zeros((0, 128), np.float32)))
        z, n, share = revisit.verify(f, rb, pb, 1, 0)
        self.assertEqual((n, share), (60, 1.0))
        np.testing.assert_allclose(z, b_from_a, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
