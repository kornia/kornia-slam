#!/usr/bin/env python3
"""verdict.py [--tier full-ab|bit-identity] --ab PIPELINE BASE HEAD [--ab ...]: dataset A/B verdict.

verdict.py --measure PIPELINE FILE [FILE ...] [--measured-on TEXT]: re-derive the bands.

BASE and HEAD are score files of one pipeline: score.py JSONL (EuRoC; ok runs only) or the
result lines reproduce.sh and check.sh print (`<seq> <window> cp_score=...`). Per sequence it
compares the median of the runs. At full-ab a row fails when head is worse than base by more
than its band in impact.toml; at bit-identity any difference fails. A planned sequence (every
sequence at full-ab, the bit-identity sequence at bit-identity) missing from either file fails too. Prints a `## Dataset A/B` section for a pull-request body;
exits 1 on any failure.

--measure reads repeated runs of one binary (several files are pooled, e.g. two series) and prints
the pipeline's `[pipelines.<name>.sequences]` table for impact.toml: per sequence the spread of
the runs, at least `floor`, rounded up to 3 significant figures, and the median wall time when the
files carry one. A deterministic pipeline (runs = 1) keeps its hand-set bands, and any spread
across its runs is reported as non-determinism. A sequence with fewer than `runs` scored runs, or
a failed run, or a spread above its median (a diverged run, not noise) gets no new band; exits 1
then.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import IMPACT, load_impact  # noqa: E402

CP_LINE = re.compile(r'^(\S+) \S+ cp_score=(\d[\d.]*)?')


def read_runs(path, key, metric, keep_failed=False):
    """{sequence: [value, ...]}; a CP line without a number (FAIL, CRASH) adds None, and so does a
    score.py run that is not ok when keep_failed is set."""
    runs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                r = json.loads(line)
                if r.get('status') == 'ok':
                    runs.setdefault(r['seq'], []).append((r.get(key) or {}).get(metric))
                elif keep_failed and r.get('seq'):
                    runs.setdefault(r['seq'], []).append(None)
            elif m := CP_LINE.match(line):
                runs.setdefault(m.group(1), []).append(float(m.group(2)) if m.group(2) else None)
    return runs


def read_walls(path):
    """{sequence: [wall seconds, ...]} of the ok score.py runs; CP lines carry no wall."""
    walls = {}
    with open(path) as f:
        for line in f:
            if line.lstrip().startswith('{'):
                r = json.loads(line)
                if r.get('status') == 'ok' and 'wall' in r:
                    walls.setdefault(r['seq'], []).append(r['wall'])
    return walls


def ceil_sig(x, digits=3):
    """x rounded up to `digits` significant figures."""
    if x <= 0:
        return 0
    e = math.floor(math.log10(x)) - digits + 1
    return round(math.ceil(round(x / 10 ** e, 9)) * 10 ** e, max(0, -e))


def measure(p, runs, walls):
    """[(sequence, old spec, new spec or None, spread or None, n, note)]."""
    rows = []
    for seq, old in p['sequences'].items():
        values = runs.get(seq, [])
        if len(values) < p['runs'] or None in values:
            note = 'a run failed or has no score' if None in values else f"needs {p['runs']} scored runs"
            rows.append((seq, old, None, None, len(values), note))
            continue
        spread = max(values) - min(values)
        new = {k: v for k, v in old.items() if k != 'measured_on'}
        if p['runs'] == 1:
            note = 'hand-set band kept' + ('; NOT deterministic' if spread else '')
        elif spread > statistics.median(values):
            new, note = None, 'spread above the median: a run diverged, not noise; rerun or drop it'
        else:
            new['band'], note = max(p['floor'], ceil_sig(spread)), ''
        if new is not None and walls.get(seq):
            new['wall_s'] = round(statistics.median(walls[seq]))
        rows.append((seq, old, new, spread, len(values), note))
    return rows


def toml_value(v):
    return json.dumps(v) if isinstance(v, str) else f'{v:g}' if isinstance(v, float) else str(v)


def measure_report(name, p, rows, measured_on):
    out = [f'# {name}: spread of repeated runs of one binary, band and wall_s before -> after']
    for seq, old, new, spread, n, note in rows:
        after = '-' if new is None else f"band {new.get('band')}, wall_s {new.get('wall_s')}"
        out.append(f"#   {seq}: {n} run(s), spread {'-' if spread is None else f'{spread:.4g}'}; "
                   f"band {old.get('band')}, wall_s {old.get('wall_s')} -> {after}"
                   + (f'; {note}' if note else ''))
    out += ['', f'[pipelines.{name}]  # replace measured_on only',
            f'measured_on = {json.dumps(measured_on)}', '', f'[pipelines.{name}.sequences]']
    for seq, old, new, *_ in rows:
        spec = new or old
        out.append(f"{seq} = {{ {', '.join(f'{k} = {toml_value(v)}' for k, v in spec.items())} }}")
    return out


def median(values):
    return statistics.median(values) if values and None not in values else None


def judge(p, tier, base, head):
    """[(sequence, base median, n, head median, n, band, verdict, failed)]."""
    rows = []
    # bit-identity runs only the pipeline's bit-identity sequence; EuRoC has none (golden fingerprint).
    planned = p['sequences'] if tier == 'full-ab' else [p['bit_identity_sequence']] if 'bit_identity_sequence' in p else []
    for seq in sorted(set(planned) | (set(base) & set(head))):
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
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ab', nargs=3, action='append', metavar=('PIPELINE', 'BASE', 'HEAD'))
    mode.add_argument('--measure', nargs='+', metavar=('PIPELINE', 'FILE'))
    ap.add_argument('--tier', choices=('full-ab', 'bit-identity'), default='full-ab')
    ap.add_argument('--measured-on', default='<kornia-slam sha (kornia-rs pin), bin md5, runs, date>')
    ap.add_argument('--impact', default=IMPACT)
    a = ap.parse_args(argv)
    impact = load_impact(a.impact)['pipelines']
    if a.measure:
        return measure_main(impact, a)
    out, fails = ['## Dataset A/B', ''], 0
    for name, base, head in a.ab:
        p = impact[name]
        rows = judge(p, a.tier, read_runs(base, p['key'], p['metric']), read_runs(head, p['key'], p['metric']))
        fails += sum(r[-1] for r in rows)
        out += section(name, p, a.tier, rows) + ['']
    out.append(f"Result: {'FAIL' if fails else 'pass'}, {fails} row(s) failed.")
    print('\n'.join(out))
    return 1 if fails else 0


def measure_main(impact, a):
    name, files = a.measure[0], a.measure[1:]
    if not files:
        sys.exit('--measure needs PIPELINE and at least one score file')
    p, runs, walls = impact[name], {}, {}
    for path in files:
        for seq, values in read_runs(path, p['key'], p['metric'], keep_failed=True).items():
            runs.setdefault(seq, []).extend(values)
        for seq, values in read_walls(path).items():
            walls.setdefault(seq, []).extend(values)
    rows = measure(p, runs, walls)
    print('\n'.join(measure_report(name, p, rows, a.measured_on)))
    return 1 if any(new is None for _, _, new, *_ in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
