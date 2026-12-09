#!/usr/bin/env python3
"""Tests for bench_compare.py on fixture criterion directories.

Run: python3 -m unittest discover -s .github/scripts -p 'test_*.py'
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_compare as bc  # noqa: E402


class BenchCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def tree(self, name, benches, prefix=None):
        """benches: id -> [median ns per round]; rounds are saved as <prefix><k>."""
        root = self.dir / name / "criterion"
        prefix = prefix or name
        for bid, vals in benches.items():
            for k, v in enumerate(vals, 1):
                p = root / bid / f"{prefix}{k}" / "estimates.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"median": {"point_estimate": v}, "mean": {"point_estimate": v * 2}}))
        return str(root)

    def run_main(self, base, head):
        out = self.dir / "out"
        with redirect_stdout(io.StringIO()) as s:
            rc = bc.main(["--base", base, "--head", head, "--out", str(out)])
        line = s.getvalue().strip()
        self.assertTrue(line.startswith("::notice title=bench-result::"))
        return json.loads((out / "result.json").read_text()), rc, json.loads(line.split("::", 2)[2])

    def test_ok(self):
        base = self.tree("b", {"track/klt": [100.0, 101.0, 100.5]})
        head = self.tree("h", {"track/klt": [102.0, 103.0, 101.0]})
        r, rc, n = self.run_main(base, head)
        self.assertEqual((r["verdict"], rc, n["verdict"]), ("ok", 0, "ok"))

    def test_8_percent_on_a_quiet_bench_regresses(self):
        base = self.tree("b", {"track/klt": [100.0, 100.5, 100.2]})
        head = self.tree("h", {"track/klt": [108.0, 108.4, 109.0]})
        r, rc, n = self.run_main(base, head)
        self.assertEqual((r["verdict"], rc), ("regress", 1))
        self.assertAlmostEqual(n["worst_slowdown"], 0.08, places=3)

    def test_8_percent_inside_4_percent_noise_is_inconclusive(self):
        base = self.tree("b", {"track/klt": [100.0, 104.0, 102.0]})
        head = self.tree("h", {"track/klt": [108.0, 110.0, 109.0]})
        r, rc, _ = self.run_main(base, head)
        self.assertEqual((r["verdict"], rc), ("inconclusive", 0))
        self.assertAlmostEqual(r["benches"]["track/klt"]["limit"], 0.12)

    def test_new_bench_is_reported_not_judged(self):
        base = self.tree("b", {"a": [100.0, 100.0, 100.0]})
        head = self.tree("h", {"a": [100.0, 100.0, 100.0], "b/new": [500.0, 500.0, 500.0]})
        r, rc, _ = self.run_main(base, head)
        self.assertEqual((r["verdict"], rc, r["benches"]["b/new"]["status"]), ("ok", 0, "new"))

    def test_removed_bench_is_reported_not_judged(self):
        base = self.tree("b", {"a": [100.0, 100.0, 100.0], "gone": [1.0, 1.0, 1.0]})
        head = self.tree("h", {"a": [100.0, 100.0, 100.0]})
        r, rc, _ = self.run_main(base, head)
        self.assertEqual((r["verdict"], rc, r["benches"]["gone"]["status"]), ("ok", 0, "removed"))

    def test_one_directory_for_a_commit_against_itself(self):
        base = self.tree("t", {"a": [100.0, 101.0, 100.0]}, prefix="b")
        head = self.tree("t", {"a": [100.5, 100.0, 101.0]}, prefix="h")
        r, rc, _ = self.run_main(base, head)
        self.assertEqual((base, r["verdict"], rc), (head, "ok", 0))

    def test_no_benches(self):
        out = self.dir / "out"
        with redirect_stdout(io.StringIO()) as s:
            rc = bc.main(["--none", "no-benches-in-base", "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertIn('"verdict":"no-benches-in-base"', s.getvalue())


if __name__ == "__main__":
    unittest.main()
