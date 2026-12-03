"""Still spans of LaMAria sequences from pseudo-GT, to start judge windows at rest.

usage: still_spans.py DATA SEQ...

For each SEQ with DATA/SEQ/ground_truth/pseudo_dense/SEQ.txt, prints the pseudo-GT speed over the
first 3 s of the recording (mean and max, m/s) and every span where the speed stays below
0.05 m/s for at least 1 s, in seconds since the first cam0 frame (the time base of check.sh).
Speed is `speed_check.pgt_speed` (cam0 positions; at rest the lever arm adds nothing).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpwindow import cam0_stamps  # noqa: E402
from speed_check import pgt_speed  # noqa: E402

STILL_MPS = 0.05
MIN_SPAN_S = 1.0
FIRST_S = 3.0


def still_spans(t, speed):
    spans, start = [], None
    for k, still in enumerate(speed < STILL_MPS):
        if still and start is None:
            start = k
        if start is not None and (not still or k == len(t) - 1):
            end = k if still else k - 1
            if t[end] - t[start] >= MIN_SPAN_S:
                spans.append((t[start], t[end]))
            start = None
    return spans


def main(data, seqs):
    for seq in seqs:
        pgt = f"{data}/{seq}/ground_truth/pseudo_dense/{seq}.txt"
        if not os.path.exists(pgt):
            print(f"{seq} no pseudo-GT")
            continue
        t0 = cam0_stamps(f"{data}/{seq}/asl/{seq}/aria/cam0/data.csv")[0]
        tg, speed = pgt_speed(pgt)
        t = (tg - t0).astype(np.float64) * 1e-9
        first = speed[t <= t[0] + FIRST_S]
        spans = still_spans(t, speed)
        print(f"{seq} pgt {t[0]:.1f}-{t[-1]:.1f}s first_3s mean={first.mean():.3f} max={first.max():.3f} m/s "
              f"still_spans={len(spans)}")
        for a, b in spans:
            print(f"  still {a:7.1f} {b:7.1f}  ({b - a:.1f} s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
