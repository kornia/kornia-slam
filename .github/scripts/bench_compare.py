#!/usr/bin/env python3
"""The bench gate's verdict: criterion medians of a base and a head tree over interleaved rounds.

    bench_compare.py --base DIR --head DIR [--base-rounds b1 b2 b3] [--head-rounds h1 h2 h3] --out OUT
    bench_compare.py --none no-benches|no-benches-in-base|skipped --out OUT

DIR is a criterion output directory (target/criterion); each round is a saved baseline
(<bench id>/<round>/estimates.json). Base and head may share one DIR (a commit against itself). Per bench id: base and head take the minimum over rounds
of median.point_estimate; slow = head/base - 1; noise = (max - min) / min of the base rounds.
A bench regresses when slow > max(0.05, 3 * noise), is inconclusive when 0.05 < slow inside that
noise guard, else ok. A bench in one tree only is reported, never judged.

Writes OUT/result.json and OUT/summary.md and prints a `bench-result` notice with one line of
JSON. Exits 1 on a regression, else 0.
"""

import argparse
import json
import sys
from pathlib import Path

SCHEMA = 1
FLOOR = 0.05
NOISE_K = 3.0


def medians(root, rounds):
    """bench id -> [median ns per round] for ids that have every round."""
    out = {}
    root = Path(root)
    for est in sorted(root.glob(f"**/{rounds[0]}/estimates.json")):
        bench = est.parent.parent
        files = [bench / r / "estimates.json" for r in rounds]
        if all(f.exists() for f in files):
            bid = bench.relative_to(root).as_posix()
            out[bid] = [json.loads(f.read_text())["median"]["point_estimate"] for f in files]
    return out


def judge_bench(base, head):
    b, h = min(base), min(head)
    slow = h / b - 1
    noise = (max(base) - min(base)) / b
    limit = max(FLOOR, NOISE_K * noise)
    status = "regress" if slow > limit else "inconclusive" if slow > FLOOR else "ok"
    return {"status": status, "slow": slow, "noise": noise, "limit": limit, "base_ns": b, "head_ns": h}


def compare(base, head):
    benches = {}
    for bid in sorted(set(base) | set(head)):
        if bid in base and bid in head:
            benches[bid] = judge_bench(base[bid], head[bid])
        else:
            benches[bid] = {"status": "new" if bid in head else "removed"}
    judged = [v for v in benches.values() if "slow" in v]
    statuses = {v["status"] for v in judged}
    verdict = "regress" if "regress" in statuses else "inconclusive" if "inconclusive" in statuses else "ok"
    worst = max((v["slow"] for v in judged), default=None)
    return {"schema": SCHEMA, "verdict": verdict, "worst_slowdown": worst, "benches": benches}


def summary(result):
    lines = [f"## Bench (base vs head): `{result['verdict']}` (advisory)", ""]
    if result["benches"]:
        lines += ["| bench | status | base ns | head ns | slow | noise guard |", "|---|---|---|---|---|---|"]
        for bid, v in result["benches"].items():
            if "slow" in v:
                lines.append(
                    f"| {bid} | {v['status']} | {v['base_ns']:.0f} | {v['head_ns']:.0f} "
                    f"| {100 * v['slow']:+.1f} % | {100 * v['limit']:.1f} % |"
                )
            else:
                lines.append(f"| {bid} | {v['status']} | | | | |")
    return "\n".join(lines) + "\n"


def notice(result):
    w = result["worst_slowdown"]
    return json.dumps(
        {"schema": SCHEMA, "verdict": result["verdict"], "worst_slowdown": None if w is None else round(w, 4)},
        separators=(",", ":"),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--head")
    ap.add_argument("--base-rounds", nargs="+", default=["b1", "b2", "b3"])
    ap.add_argument("--head-rounds", nargs="+", default=["h1", "h2", "h3"])
    ap.add_argument("--none", choices=["no-benches", "no-benches-in-base", "skipped"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.none:
        result = {"schema": SCHEMA, "verdict": a.none, "worst_slowdown": None, "benches": {}}
    elif a.base and a.head:
        result = compare(medians(a.base, a.base_rounds), medians(a.head, a.head_rounds))
    else:
        ap.error("give --base and --head, or --none")
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "summary.md").write_text(summary(result))
    print(f"::notice title=bench-result::{notice(result)}")
    return 1 if result["verdict"] == "regress" else 0


if __name__ == "__main__":
    sys.exit(main())
