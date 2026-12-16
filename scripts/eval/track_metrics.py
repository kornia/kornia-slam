#!/usr/bin/env python3
"""track_metrics.py TRACKS [TRACKS ...]: statistics of track files, one JSON line per file.

Reads the layout of `kornia-slam --tracks-out` (scripts/eval/README.md lists the keys). A file that
`--tracks-in` would refuse gets {"file": .., "error": reason}; the script then exits 1.
"""
import argparse
import collections
import json
import math
import re
import statistics
import sys

# The number forms Rust's `parse` takes: ASCII digits, no `_`, no `-` on an unsigned id.
STAMP = re.compile(r'[+-]?[0-9]+')
UINT = re.compile(r'\+?[0-9]+')
FLOAT = re.compile(r'[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?')


def read_tracks(path):
    """Frames by stamp, each a (timestamp_ns, [(camera, track, x, y), ...]) pair."""
    frames, tracks = {}, None
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            fields = line.split()
            try:
                if line.startswith('frame ') and len(fields) == 2 and STAMP.fullmatch(fields[1]):
                    stamp = int(fields[1])
                    if not -2**63 <= stamp < 2**63:
                        raise ValueError(f'frame stamp out of the i64 range, got `{line}`')
                    if stamp in frames:
                        raise ValueError(f'frame {stamp} is repeated')
                    tracks = []
                    frames[stamp] = tracks
                elif len(fields) == 4 and tracks is not None and all(
                        form.fullmatch(field) for form, field in zip((UINT, UINT, FLOAT, FLOAT), fields)):
                    track = (int(fields[0]), int(fields[1]), float(fields[2]), float(fields[3]))
                    camera, landmark, x, y = track
                    if camera not in (0, 1) or not 0 <= landmark < 2**64 or not (math.isfinite(x) and math.isfinite(y)):
                        raise ValueError(f'camera 0 or 1, track in the u64 range at a finite pixel, got `{line}`')
                    if tracks and tracks[-1][:2] >= track[:2]:
                        raise ValueError(f'tracks must be sorted by (camera, track) without repeats, got `{line}`')
                    tracks.append(track)
                else:
                    raise ValueError(f'expected `frame <timestamp_ns>` or `<camera> <track> <x_px> <y_px>`, got `{line}`')
            except ValueError as e:
                raise ValueError(f'{path}:{n}: {e}') from None
    # `--tracks-in` replays frames by stamp, whatever their order in the file.
    return sorted(frames.items())


def nearest_rank(values, q):
    s = sorted(values)
    return s[max(1, math.ceil(q * len(s))) - 1] if s else None


def metrics(frames):
    n = len(frames)
    left_n = right_n = new_n = 0
    rows, life, previous = [], collections.Counter(), set()
    for _, tracks in frames:
        left = {t: y for c, t, _, y in tracks if c == 0}
        left_n += len(left)
        right_n += sum(c == 1 for c, *_ in tracks)
        new_n += len(left.keys() - previous)
        previous = left.keys()
        life.update(left.keys())
        rows += [abs(left[t] - y) for c, t, _, y in tracks if c == 1 and t in left]
    lives = list(life.values())
    return {
        'frames': n,
        'empty_frames': sum(not tracks for _, tracks in frames),
        'left': left_n / n if n else None,
        'right': right_n / n if n else None,
        'stereo_share': len(rows) / left_n if left_n else None,
        'new_left': new_n / n if n else None,
        'track_frames_mean': statistics.fmean(lives) if lives else None,
        'track_frames_median': statistics.median(lives) if lives else None,
        'track_frames_p90': nearest_rank(lives, 0.9),
        'row_px_median': statistics.median(rows) if rows else None,
        'row_px_p90': nearest_rank(rows, 0.9),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('tracks', nargs='+', help='track files written by --tracks-out')
    a = ap.parse_args()
    failed = False
    for path in a.tracks:
        try:
            record = {'file': path, **metrics(read_tracks(path))}
        except (OSError, ValueError) as e:
            record, failed = {'file': path, 'error': str(e)}, True
        print(json.dumps(record))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
