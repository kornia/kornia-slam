#!/usr/bin/env python3
"""The golden gate's verdict over the runs golden.sh wrote to OUT.

    golden_verdict.py OUT --event EVENT --label-by LOGIN|none [--skip]

Verdicts: identical (head output == base output on every gating row), changed (a gating row
differs and a second base run reproduces the first), changed-allowed (changed, and a core
maintainer labelled the PR `changes-defaults`), unstable (a base run did not reproduce itself),
invalid (a gating run failed, the vio trajectory is not one pose per clip frame, the control run
matches the head, or a pull request compares a commit with itself), skipped (--skip: nothing the
gate covers changed). Rows outside GATING_ROWS (env, default "vio") are reported, never gating.

Writes OUT/result.json and OUT/summary.md and prints a `golden-result` notice with one line of
JSON. Exits 0 on identical, skipped and changed-allowed, and on changed after a push or a
schedule (already merged); else 1.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = 1
ROWS = ("vio", "orb", "ba")
PR_EVENTS = ("pull_request", "merge_group")
MERGED_EVENTS = ("push", "schedule")
NEXT_STEP = {
    "identical": "Nothing to do: the default output is bit-identical to the base.",
    "skipped": "Nothing to do: no file the gate covers changed.",
    "changed-allowed": "A core maintainer accepted the change of the default output.",
    "changed": "The default output changed. If that is intended, state why and the dataset numbers "
    "in the PR; a core maintainer then adds the `changes-defaults` label. Otherwise find the "
    "first differing pose.",
    "unstable": "A base run did not reproduce itself: the gate cannot judge this run. A "
    "maintainer looks at the runner before re-running.",
    "invalid": "The gate could not compare the runs; see the reasons.",
}


def read_env(out):
    env = {}
    p = out / "golden.env"
    if p.exists():
        for line in p.read_text().splitlines():
            k, _, v = line.partition("=")
            env[k] = v
    return env


def run_dir(out, arm):
    d = out / "runs" / f"{arm}_MH_01_easy_s0_r1"
    return d if d.exists() else out / "runs" / arm


def outputs(out, row, arm):
    if row == "vio":
        return [run_dir(out, arm) / "traj.txt", out / f"{arm}.states"]
    if row == "orb":
        return [run_dir(out, arm) / "traj.txt"]
    return [out / f"{arm}.ba.txt"]


def done(out, arm):
    """(rc, wall) from the run's done file; rc None when the run never finished."""
    p = run_dir(out, arm) / "done"
    if not p.exists():
        return None, None
    kv = dict(x.split("=", 1) for x in p.read_text().split() if "=" in x)
    return int(kv.get("rc", -1)), int(kv.get("wall", 0))


def digest(paths):
    if not all(p.exists() for p in paths):
        return None
    h = hashlib.md5()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def first_diff_line(a, b):
    if not (a.exists() and b.exists()):
        return None
    la, lb = a.read_text().splitlines(), b.read_text().splitlines()
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x != y:
            return i
    return None if len(la) == len(lb) else min(len(la), len(lb)) + 1


def frame_ms_p50(out, arm):
    p = run_dir(out, arm) / "err.log"
    if not p.exists():
        return None
    m = re.search(r"\[summary\] vio_frame frame_ms_p50=([0-9.]+)", p.read_text())
    return float(m.group(1)) if m else None


def judge_row(out, row, aa):
    """One row's status: identical, changed, unstable or error, with its evidence."""
    arms = ["base", "head", "base2"] + (["ctrl"] if row == "vio" else [])
    md5 = {a: digest(outputs(out, row, f"{row}-{a}")) for a in arms}
    rc = {a: done(out, f"{row}-{a}")[0] for a in arms}
    wall = {a: done(out, f"{row}-{a}")[1] for a in arms}
    r = {"md5": md5, "rc": rc, "wall_s": wall, "first_diff_line": None, "reason": ""}
    needed = ["base", "head"] + (["ctrl"] if row == "vio" else [])
    bad = [a for a in needed if rc[a] != 0 or md5[a] is None]
    if bad:
        r["status"], r["reason"] = "error", f"run failed or wrote no output: {', '.join(bad)}"
        return r
    if md5["base"] == md5["head"]:
        r["status"] = "identical"
        return r
    traj = outputs(out, row, f"{row}-base")[0], outputs(out, row, f"{row}-head")[0]
    r["first_diff_line"] = first_diff_line(*traj)
    if aa:
        r["status"], r["reason"] = "unstable", "one commit against itself gave two outputs"
    elif rc["base2"] != 0 or md5["base2"] is None:
        r["status"], r["reason"] = "error", "outputs differ and the second base run is missing"
    elif md5["base2"] != md5["base"]:
        r["status"], r["reason"] = "unstable", "the second base run differs from the first"
    else:
        r["status"] = "changed"
    return r


def count_poses(path):
    if not path.exists():
        return 0
    return sum(1 for x in path.read_text().splitlines() if x.strip() and not x.startswith("#"))


def judge(out, event, label_by, gating):
    env = read_env(out)
    base_sha, head_sha = env.get("base_sha", ""), env.get("head_sha", "")
    aa = base_sha == head_sha
    present = [r for r in ROWS if r in env.get("rows", "").split()]
    rows = {r: judge_row(out, r, aa) for r in present}
    for r in rows:
        rows[r]["gating"] = r in gating
    reasons = []
    for r in gating:
        if r not in rows:
            reasons.append(f"gating row {r} did not run")
        elif rows[r]["status"] == "error":
            reasons.append(f"{r}: {rows[r]['reason']}")
    if "vio" in rows and rows["vio"]["status"] != "error":
        frames = int(env.get("frames", "0"))
        n = count_poses(outputs(out, "vio", "vio-head")[0])
        if n != frames:
            reasons.append(f"vio: {n} poses for {frames} clip frames")
        if rows["vio"]["md5"]["ctrl"] == rows["vio"]["md5"]["head"]:
            reasons.append("vio: the control run matches the head: the gate sees no change")
    if event in PR_EVENTS and aa:
        reasons.append(f"{event}: base and head are the same commit")
    statuses = [rows[r]["status"] for r in gating if r in rows]
    if reasons:
        verdict = "invalid"
    elif "unstable" in statuses:
        verdict = "unstable"
    elif "changed" in statuses:
        verdict = "changed" if label_by == "none" else "changed-allowed"
    else:
        verdict = "identical"
    for r in rows:
        if not rows[r]["gating"] and rows[r]["status"] != "identical":
            reasons.append(f"{r} (report-only): {rows[r]['status']} {rows[r]['reason']}".strip())
    return {
        "schema": SCHEMA,
        "verdict": verdict,
        "event": event,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "base_bin_md5": env.get("base_bin_md5", ""),
        "head_bin_md5": env.get("head_bin_md5", ""),
        "label_by": label_by,
        "gating_rows": list(gating),
        "rows": rows,
        "frame_ms_p50": {"base": frame_ms_p50(out, "vio-base"), "head": frame_ms_p50(out, "vio-head")},
        "wall_s": int(env["wall"]) if env.get("wall", "").isdigit() else None,
        "reasons": reasons,
    }


def notice(result):
    """The one-line JSON the triage bot reads: enums and numbers only."""
    vio = result["rows"].get("vio", {})
    return json.dumps(
        {
            "schema": SCHEMA,
            "verdict": result["verdict"],
            "rows": {r: v["status"] for r, v in result["rows"].items()},
            "first_diff_line": vio.get("first_diff_line"),
            "frame_ms_p50_base": result["frame_ms_p50"]["base"],
            "frame_ms_p50_head": result["frame_ms_p50"]["head"],
        },
        separators=(",", ":"),
    )


def summary(result):
    lines = [
        f"## Golden (default output): `{result['verdict']}`",
        "",
        NEXT_STEP[result["verdict"]],
        "",
    ]
    if result["rows"]:
        lines += ["| row | gating | status | first diff line | base md5 | head md5 |", "|---|---|---|---|---|---|"]
        for r, v in result["rows"].items():
            lines.append(
                f"| {r} | {'yes' if v['gating'] else 'no'} | {v['status']} | {v['first_diff_line'] or ''} "
                f"| `{(v['md5']['base'] or '')[:12]}` | `{(v['md5']['head'] or '')[:12]}` |"
            )
        lines.append("")
    lines += [f"- {x}" for x in result["reasons"]]
    p50 = result["frame_ms_p50"]
    lines += [
        f"- base `{result['base_sha'][:12]}` bin `{result['base_bin_md5'][:12]}`, "
        f"head `{result['head_sha'][:12]}` bin `{result['head_bin_md5'][:12]}`",
        f"- vio frame_ms_p50 base {p50['base']} head {p50['head']} (advisory, shared runner)",
        f"- event `{result['event']}`, changes-defaults by `{result['label_by']}`, wall {result['wall_s']} s",
        "",
    ]
    return "\n".join(lines)


def exit_code(result):
    v = result["verdict"]
    if v in ("identical", "skipped", "changed-allowed"):
        return 0
    return 0 if v == "changed" and result["event"] in MERGED_EVENTS else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--event", required=True)
    ap.add_argument("--label-by", default="none")
    ap.add_argument("--skip", action="store_true", help="nothing the gate covers changed")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gating = [r for r in os.environ.get("GATING_ROWS", "vio").split() if r in ROWS]
    if a.skip:
        env = read_env(out)
        result = {
            "schema": SCHEMA, "verdict": "skipped", "event": a.event,
            "base_sha": env.get("base_sha", ""), "head_sha": env.get("head_sha", ""),
            "base_bin_md5": "", "head_bin_md5": "", "label_by": a.label_by,
            "gating_rows": gating, "rows": {}, "frame_ms_p50": {"base": None, "head": None},
            "wall_s": None, "reasons": [],
        }
    else:
        result = judge(out, a.event, a.label_by, gating)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "summary.md").write_text(summary(result))
    print(f"::notice title=golden-result::{notice(result)}")
    return exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
