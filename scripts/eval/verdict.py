#!/usr/bin/env python3
"""verdict.py [--tier full-ab|bit-identity] --ab PIPELINE BASE HEAD [--ab ...]: dataset A/B verdict.

BASE and HEAD are score files of one pipeline: score.py JSONL (EuRoC; ok runs only) or the
result lines reproduce.sh and check.sh print (`<seq> <window> cp_score=...`). Per sequence it
compares the median of the runs. At full-ab a row fails when head is worse than base by more
than its band in impact.toml; at bit-identity any difference fails. A sequence of the pipeline
missing from either file fails too. Prints a `## Dataset A/B` section for a pull-request body;
exits 1 on any failure.
"""
import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import IMPACT, load_impact  # noqa: E402

CP_LINE = re.compile(r'^(\S+) \S+ cp_score=(\d[\d.]*)?')


def read_runs(path, key, metric):
    """{sequence: [value, ...]}; a CP line without a number (FAIL, CRASH) adds None."""
    runs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                r = json.loads(line)
                if r.get('status') == 'ok':
                    runs.setdefault(r['seq'], []).append((r.get(key) or {}).get(metric))
            elif m := CP_LINE.match(line):
                runs.setdefault(m.group(1), []).append(float(m.group(2)) if m.group(2) else None)
    return runs


def median(values):
    return statistics.median(values) if values and None not in values else None


def judge(p, tier, base, head):
    """[(sequence, base median, n, head median, n, band, verdict, failed)]."""
    rows = []
    for seq in sorted(set(p['sequences']) | (set(base) & set(head))):
        b, h = base.get(seq, []), head.get(seq, [])
        mb, mh = median(b), median(h)
        band = 0 if tier == 'bit-identity' else p['sequences'].get(seq, {}).get('band')
        if mb is None or mh is None:
            verdict, failed = ('missing' if not b or not h else 'no score'), True
        elif band is None:
            verdict, failed = 'no band in impact.toml, not judged', False
        else:
            worse = (mh - mb) if p['better'] == 'lower' else (mb - mh)
            if tier == 'bit-identity' and mh != mb:
                verdict, failed = 'differs', True
            elif worse > band:
                verdict, failed = 'worse, outside band', True
            elif -worse > band:
                verdict, failed = 'better, outside band', False
            else:
                verdict, failed = 'inside band', False
        rows.append((seq, mb, len(b), mh, len(h), band, verdict, failed))
    return rows


def fmt(v, n):
    return '-' if v is None else f'{v:.4g} ({n})'


def section(name, p, tier, rows):
    out = [f"### {name} ({tier})", '',
           f"`{p['metric']}`, {p['better']} is better; median (runs) per arm. "
           f"Bands measured on {p['measured_on']}.", '',
           '| sequence | base | head | head - base | band | verdict |', '|---|---:|---:|---:|---:|---|']
    for seq, mb, nb, mh, nh, band, verdict, failed in rows:
        delta = '-' if mb is None or mh is None else f'{mh - mb:+.4g}'
        out.append(f"| {seq} | {fmt(mb, nb)} | {fmt(mh, nh)} | {delta} | "
                   f"{'-' if band is None else f'{band:g}'} | {'**FAIL** ' if failed else ''}{verdict} |")
    out += [f"\n{seq}: band measured on {s['measured_on']}." for seq, s in p['sequences'].items()
            if 'measured_on' in s and tier == 'full-ab']
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ab', nargs=3, action='append', metavar=('PIPELINE', 'BASE', 'HEAD'), required=True)
    ap.add_argument('--tier', choices=('full-ab', 'bit-identity'), default='full-ab')
    ap.add_argument('--impact', default=IMPACT)
    a = ap.parse_args(argv)
    impact = load_impact(a.impact)['pipelines']
    out, fails = ['## Dataset A/B', ''], 0
    for name, base, head in a.ab:
        p = impact[name]
        rows = judge(p, a.tier, read_runs(base, p['key'], p['metric']), read_runs(head, p['key'], p['metric']))
        fails += sum(r[-1] for r in rows)
        out += section(name, p, a.tier, rows) + ['']
    out.append(f"Result: {'FAIL' if fails else 'pass'}, {fails} row(s) failed.")
    print('\n'.join(out))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
