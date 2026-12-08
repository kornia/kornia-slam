#!/usr/bin/env python3
"""Tests for fetch_euroc_clip.py on a tiny synthetic sequence, as a tree and as a nested zip
served over HTTP Range requests.

Run: python3 -m unittest discover -s .github/scripts -p 'test_*.py'
"""

import hashlib
import http.server
import io
import sys
import tempfile
import threading
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_euroc_clip as clip  # noqa: E402

T0 = 1_000_000_000_000
DT_CAM = 50_000_000
DT_IMU = 5_000_000


def synthetic_files():
    """rel path under mav0 -> bytes: 6 cam0 frames, cam1 with one extra frame, 0.5 s of IMU."""
    files = {"body.yaml": b"comment: body\n"}
    for cam, n in (("cam0", 6), ("cam1", 7)):
        rows = [b"#timestamp [ns],filename\r\n"]
        for k in range(n):
            t = T0 + k * DT_CAM
            rows.append(b"%d,%d.png\r\n" % (t, t))
            files[f"{cam}/data/{t}.png"] = b"png-%s-%d" % (cam.encode(), k)
        files[f"{cam}/data.csv"] = b"".join(rows)
        files[f"{cam}/sensor.yaml"] = b"sensor: " + cam.encode() + b"\n"
    imu = [b"#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n"]
    imu += [b"%d,0,0,0,0,0,9.8\n" % (T0 - 10_000_000 + k * DT_IMU) for k in range(100)]
    files["imu0/data.csv"] = b"".join(imu)
    files["imu0/sensor.yaml"] = b"sensor: imu0\n"
    return files


def write_tree(root, files):
    for rel, data in files.items():
        p = Path(root) / "mav0" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def nested_zip(files):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in files.items():
            z.writestr("mav0/" + rel, data)
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("machine_hall/readme.txt", b"other member")
        z.writestr(clip.MEMBER, inner.getvalue())
    return outer.getvalue()


def range_server(body):
    """A local HTTP server for `body` that answers single Range requests."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            # As the real server: no length on HEAD.
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            lo, hi = self.headers["Range"].split("=")[1].split("-")
            part = body[int(lo) : int(hi) + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(body)}")
            self.send_header("ETag", '"abc123"')
            self.end_headers()
            self.wfile.write(part)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class FetchEurocClipTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.files = synthetic_files()
        write_tree(self.dir / "src", self.files)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *args):
        with redirect_stdout(io.StringIO()):
            return clip.main(list(args))

    def test_trim_keeps_first_frames_and_their_span(self):
        out = self.dir / "a"
        self.assertEqual(self.run_main("--out", str(out), "--frames", "4", "--from-tree", str(self.dir / "src")), 0)
        mav0 = out / clip.SEQ / "mav0"
        cam0 = (mav0 / "cam0/data.csv").read_bytes().splitlines()
        cam1 = (mav0 / "cam1/data.csv").read_bytes().splitlines()
        self.assertEqual(len(cam0), 1 + 4)
        self.assertEqual(len(cam1), 1 + 4)
        self.assertTrue((mav0 / "cam0/data.csv").read_bytes().endswith(b"\r\n"))
        self.assertEqual(len(list((mav0 / "cam0/data").iterdir())), 4)
        self.assertEqual(len(list((mav0 / "cam1/data").iterdir())), 4)
        self.assertEqual((mav0 / "body.yaml").read_bytes(), self.files["body.yaml"])

    def test_imu_cut_at_last_frame_plus_tail(self):
        out = self.dir / "a"
        self.run_main("--out", str(out), "--frames", "4", "--from-tree", str(self.dir / "src"))
        rows = (out / clip.SEQ / "mav0/imu0/data.csv").read_bytes().splitlines()[1:]
        last_cam = T0 + 3 * DT_CAM
        stamps = [int(r.split(b",")[0]) for r in rows]
        self.assertEqual(stamps[0], T0 - 10_000_000)
        self.assertLessEqual(stamps[-1], last_cam + clip.IMU_TAIL_NS)
        self.assertGreater(stamps[-1] + DT_IMU, last_cam + clip.IMU_TAIL_NS)

    def test_manifest_stable_across_builds_and_sources(self):
        a, b, c = (self.dir / x for x in "abc")
        self.run_main("--out", str(a), "--frames", "4", "--from-tree", str(self.dir / "src"))
        self.run_main("--out", str(b), "--frames", "4", "--from-tree", str(self.dir / "src"))
        srv = range_server(nested_zip(self.files))
        try:
            url = f"http://127.0.0.1:{srv.server_port}/content"
            self.assertEqual(self.run_main("--out", str(c), "--frames", "4", "--from-url", url), 0)
        finally:
            srv.shutdown()
            srv.server_close()
        ma = (a / "manifest.sha256").read_text()
        self.assertEqual(ma, (b / "manifest.sha256").read_text())
        self.assertEqual(ma, (c / "manifest.sha256").read_text())
        self.assertEqual(len(ma.splitlines()), 4 + 4 + 2 + 2 + 2 + 1)
        self.assertFalse((c / "inner.zip").exists())
        self.assertIn("etag=abc123", (c / "CLIP.txt").read_text())

    def test_expect_mismatch_exits_1(self):
        out = self.dir / "a"
        self.run_main("--out", str(out), "--frames", "4", "--from-tree", str(self.dir / "src"))
        good = hashlib.sha256((out / "manifest.sha256").read_bytes()).hexdigest()
        exp = self.dir / "clip.sha256"
        exp.write_text(f"{good}  manifest.sha256\n")
        src = ("--out", str(out), "--from-tree", str(self.dir / "src"), "--expect", str(exp))
        self.assertEqual(self.run_main(*src, "--frames", "4"), 0)
        with redirect_stdout(io.StringIO()), open("/dev/null", "w") as null:
            err, sys.stderr = sys.stderr, null
            try:
                self.assertEqual(clip.main([*src, "--frames", "3"]), 1)
            finally:
                sys.stderr = err


if __name__ == "__main__":
    unittest.main()
