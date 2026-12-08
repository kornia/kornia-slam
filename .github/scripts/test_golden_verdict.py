#!/usr/bin/env python3
"""Tests for golden_verdict.py: every verdict and guard on fixture run directories.

Run: python3 -m unittest discover -s .github/scripts -p 'test_*.py'
"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_verdict as gv  # noqa: E402

FRAMES = 3
POSES = "".join(f"{k} 0 0 0 0 0 0 1\n" for k in range(FRAMES))
OTHER = "0 0 0 0 0 0 0 1\n1 9 0 0 0 0 0 1\n2 0 0 0 0 0 0 1\n"
CTRL = "".join(f"{k} 5 0 0 0 0 0 1\n" for k in range(FRAMES))


class GoldenVerdictTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.env = {"base_sha": "b" * 40, "head_sha": "h" * 40, "base_bin_md5": "1" * 32,
                    "head_bin_md5": "2" * 32, "frames": str(FRAMES), "rows": "vio orb ba", "wall": "60"}

    def tearDown(self):
        self.tmp.cleanup()

    def arm(self, arm, traj, rc=0, states="s\n"):
        row = arm.split("-")[0]
        d = self.out / "runs" / (arm if row == "ba" else f"{arm}_MH_01_easy_s0_r1")
        d.mkdir(parents=True, exist_ok=True)
        (d / "done").write_text(f"rc={rc} wall=20 load_end=1 1 1\n")
        if row == "vio":
            (d / "traj.txt").write_text(traj)
            (self.out / f"{arm}.states").write_text(states)
            (d / "err.log").write_text("[summary] vio_frame frame_ms_p50=12.5 frame_ms_p99=20.0\n")
        elif row == "orb":
            (d / "traj.txt").write_text(traj)
        else:
            (self.out / f"{arm}.ba.txt").write_text(traj)

    def fixture(self, head=POSES, ctrl=CTRL, base2=None, orb_head=POSES, ba_head=POSES):
        for row, h in (("vio", head), ("orb", orb_head), ("ba", ba_head)):
            self.arm(f"{row}-base", POSES)
            self.arm(f"{row}-head", h)
        self.arm("vio-ctrl", ctrl)
        if base2 is not None:
            self.arm("vio-base2", base2)

    def verdict(self, event="pull_request", label_by="none", gating="vio"):
        (self.out / "golden.env").write_text("".join(f"{k}={v}\n" for k, v in self.env.items()))
        with mock.patch.dict(os.environ, {"GATING_ROWS": gating}), redirect_stdout(io.StringIO()) as s:
            rc = gv.main([str(self.out), "--event", event, "--label-by", label_by])
        result = json.loads((self.out / "result.json").read_text())
        line = s.getvalue().strip()
        self.assertTrue(line.startswith("::notice title=golden-result::"))
        self.assertEqual(json.loads(line.split("::", 2)[2])["verdict"], result["verdict"])
        return result, rc

    def test_identical(self):
        self.fixture()
        r, rc = self.verdict()
        self.assertEqual((r["verdict"], rc), ("identical", 0))
        self.assertEqual(r["frame_ms_p50"], {"base": 12.5, "head": 12.5})

    def test_changed_fails_a_pull_request(self):
        self.fixture(head=OTHER, base2=POSES)
        r, rc = self.verdict()
        self.assertEqual((r["verdict"], rc), ("changed", 1))
        self.assertEqual(r["rows"]["vio"]["first_diff_line"], 2)

    def test_changed_allowed_with_label(self):
        self.fixture(head=OTHER, base2=POSES)
        r, rc = self.verdict(label_by="core-user")
        self.assertEqual((r["verdict"], rc), ("changed-allowed", 0))

    def test_changed_after_merge_passes(self):
        self.fixture(head=OTHER, base2=POSES)
        for event in ("push", "schedule"):
            r, rc = self.verdict(event=event)
            self.assertEqual((r["verdict"], rc), ("changed", 0))

    def test_states_change_alone_is_a_change(self):
        self.fixture(base2=POSES)
        (self.out / "vio-head.states").write_text("other\n")
        r, _ = self.verdict()
        self.assertEqual(r["verdict"], "changed")

    def test_unstable_when_base_does_not_reproduce(self):
        self.fixture(head=OTHER, base2=CTRL)
        r, rc = self.verdict(label_by="core-user")
        self.assertEqual((r["verdict"], rc), ("unstable", 1))

    def test_a_difference_on_one_commit_is_unstable(self):
        self.env["head_sha"] = self.env["base_sha"]
        self.fixture(head=OTHER, base2=POSES)
        r, rc = self.verdict(event="schedule")
        self.assertEqual((r["verdict"], rc), ("unstable", 1))

    def test_invalid_on_failed_run(self):
        self.fixture()
        self.arm("vio-head", POSES, rc=124)
        r, rc = self.verdict()
        self.assertEqual((r["verdict"], rc), ("invalid", 1))

    def test_invalid_on_missing_base2(self):
        self.fixture(head=OTHER)
        r, _ = self.verdict()
        self.assertEqual(r["verdict"], "invalid")

    def test_invalid_on_pose_count(self):
        self.env["frames"] = "4"
        self.fixture()
        r, _ = self.verdict()
        self.assertEqual(r["verdict"], "invalid")
        self.assertIn("3 poses for 4", r["reasons"][0])

    def test_invalid_when_control_matches_head(self):
        self.fixture(ctrl=POSES)
        r, _ = self.verdict()
        self.assertEqual(r["verdict"], "invalid")

    def test_invalid_when_a_pull_request_compares_one_commit(self):
        self.env["head_sha"] = self.env["base_sha"]
        self.fixture()
        for event in ("pull_request", "merge_group"):
            r, rc = self.verdict(event=event)
            self.assertEqual((r["verdict"], rc), ("invalid", 1))
        r, rc = self.verdict(event="workflow_dispatch")
        self.assertEqual((r["verdict"], rc), ("identical", 0))

    def test_report_only_rows_never_block(self):
        self.fixture(orb_head=OTHER, ba_head=OTHER)
        self.arm("orb-head", OTHER, rc=1)
        r, rc = self.verdict()
        self.assertEqual((r["verdict"], rc), ("identical", 0))
        self.assertEqual(r["rows"]["orb"]["status"], "error")
        self.assertEqual(r["rows"]["ba"]["status"], "error")
        self.assertEqual(len(r["reasons"]), 2)

    def test_gating_rows_from_env(self):
        self.fixture(orb_head=OTHER)
        r, rc = self.verdict(gating="vio orb")
        self.assertEqual((r["verdict"], rc), ("invalid", 1))

    def test_missing_gating_row_is_invalid(self):
        self.env["rows"] = "orb ba"
        self.fixture()
        r, _ = self.verdict()
        self.assertEqual(r["verdict"], "invalid")

    def test_skipped(self):
        with redirect_stdout(io.StringIO()):
            rc = gv.main([str(self.out), "--event", "pull_request", "--skip"])
        r = json.loads((self.out / "result.json").read_text())
        self.assertEqual((r["verdict"], rc), ("skipped", 0))
        self.assertIn("skipped", (self.out / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()
