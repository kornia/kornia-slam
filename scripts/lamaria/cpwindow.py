"""Window helpers for scripts/lamaria/check.sh (stdlib only).

cut   CP_JSON CAM0_CSV START END OUT_JSON
      Keep each control point's detections inside [START, END] s (seconds since
      the first cam0 frame); drop points left with fewer than 2. Prints the
      kept points and how many have a surveyed height ("<kept> <with_height>");
      the evaluator's initial alignment needs at least 3 with height.
spans CP_JSON CAM0_CSV
      Each control point's first and last detection (s) and whether it has a height,
      to pick windows.
stats CAM0_CSV START END TRAJ
      Frames in the window without a pose within 1 ms (the evaluator's
      association), segments: 1 + gaps over 1 s between poses, and worlds:
      1 + `# segment` lines (a restart with continuous poses is one segment
      but a new world).
"""

import bisect
import json
import sys

MATCH_NS = 1_000_000
GAP_NS = 1_000_000_000


def cam0_stamps(csv):
    return [int(line.split(",")[0]) for line in open(csv) if line[0].isdigit()]


def window_ns(stamps, start, end):
    t0 = stamps[0]
    lo = t0 + int(float(start) * 1e9)
    hi = t0 + int(float(end) * 1e9) if end != "end" else stamps[-1]
    return lo, hi


def cut(cp_json, csv, start, end, out):
    d = json.load(open(cp_json))
    lo, hi = window_ns(cam0_stamps(csv), start, end)
    kept = {}
    for key, cp in d["control_points"].items():
        names = [n for n in cp["image_names"] if lo <= d["images"][n]["timestamp"] <= hi]
        if len(names) >= 2:
            kept[key] = dict(cp, image_names=names)
    d["control_points"] = kept
    json.dump(d, open(out, "w"))
    with_height = sum(cp["measurement"][2] is not None for cp in kept.values())
    print(len(kept), with_height)


def spans(cp_json, csv):
    d = json.load(open(cp_json))
    t0 = cam0_stamps(csv)[0]
    rows = []
    for key, cp in d["control_points"].items():
        ts = [d["images"][n]["timestamp"] for n in cp["image_names"]]
        if ts:
            rows.append(((min(ts) - t0) / 1e9, (max(ts) - t0) / 1e9, key, cp["measurement"][2] is not None))
    for a, b, key, h in sorted(rows):
        print(f"{a:7.1f} {b:7.1f}  {key:>8}  {'height' if h else '-'}")


def stats(csv, start, end, traj):
    stamps = cam0_stamps(csv)
    lo, hi = window_ns(stamps, start, end)
    frames = [t for t in stamps if lo <= t <= hi]
    lines = open(traj).read().splitlines()
    poses = sorted(int(float(line.split()[0])) for line in lines if line.strip() and not line.startswith("#"))
    worlds = 1 + sum(line.startswith("# segment") for line in lines) if poses else 0

    def posed(t):
        i = bisect.bisect_left(poses, t)
        return any(0 <= j < len(poses) and abs(poses[j] - t) <= MATCH_NS for j in (i - 1, i))

    missing = sum(not posed(t) for t in frames)
    inside = [t for t in poses if lo <= t <= hi]
    gaps = sum(1 for a, b in zip(inside, inside[1:]) if b - a > GAP_NS)
    print(f"frames={len(frames)} frames_without_pose={missing} segments={1 + gaps if inside else 0} worlds={worlds}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"cut": cut, "stats": stats, "spans": spans}[cmd](*args)
