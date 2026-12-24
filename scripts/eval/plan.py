#!/usr/bin/env python3
"""plan.py --base REF [--head REF] [--defaults-change] [--json]: the dataset checks a change needs.

Maps the files changed between the merge base of BASE and HEAD (default HEAD) through impact.toml
to pipelines, and prints for each the tier, commands, sequences, runs and a rough wall time. A
`.rs` file whose diff changes only comments or blank lines maps to none. --defaults-change raises
every mapped pipeline to full-ab. Placeholders in the commands: $BASE (a worktree at the merge
base, built like the head), $EUROC (EuRoC root), and reproduce.sh's env for LaMAria.
"""
import argparse
import json
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '.github', 'scripts'))
from pr_shape import code_paths, git, matches  # noqa: E402

IMPACT = os.path.join(HERE, 'impact.toml')
TIERS = ('none', 'bit-identity', 'full-ab')
QUOTED = re.compile(r'[\x00-\x1f"\\\x7f]')


def load_impact(path=IMPACT):
    with open(path, 'rb') as f:
        return tomllib.load(f)


def changed(base, head):
    """(merge base, changed files with both sides of a rename, paths with a changed code line).

    Reads git objects only, so the pull-request gate calls it on an unchecked-out head too.
    """
    code, seen = code_paths(base, head)
    merge_base = git('merge-base', base, head).strip()
    files = [f for f in git('diff', '--name-only', '-z', '--no-renames', f'{merge_base}..{head}').split('\0') if f]
    # git quotes a patch header path with a quote, backslash or control byte, so its lines were
    # not read: count it as code.
    code |= {f for f in files if f not in seen and QUOTED.search(f)}
    # A file git reads as binary has no patch lines either: fail closed and count it as code.
    code |= {f for f in binary_paths(merge_base, head) if f not in seen}
    return merge_base, files, code


def binary_paths(merge_base, head):
    """Changed paths git reports as binary; attributes from the merge base, no textconv."""
    env = {**os.environ, 'GIT_ATTR_SOURCE': merge_base}
    out = git('diff', '--numstat', '-z', '--no-renames', '--no-ext-diff', '--no-textconv',
              f'{merge_base}..{head}', env=env)
    rows = (r.split('\t', 2) for r in out.split('\0') if r)
    return {path for added, deleted, path in rows if added == '-' or deleted == '-'}


def classify(path, impact, code=None):
    """(rule name, pipelines, tier) of one changed file; code: paths with a changed code line."""
    if code is not None and path.endswith('.rs') and path not in code:
        return 'comments only', [], 'none'
    for rule in impact['rule']:
        if matches(path, rule['paths']):
            tier = rule.get('tier', 'bit-identity') if rule['pipelines'] else 'none'
            return rule['name'], rule['pipelines'], tier
    return None, [], 'none'


def euroc_commands(name, p, tier, seqs):
    paths = ' '.join(f'$EUROC/{s}' for s in seqs)
    env = f"RUNS={p['runs']} PACE={p['pace']} CPUS=0,1 VOCAB=weights/ORBvoc.txt"
    return [f"BIN=$BASE/target/release/kornia-slam {env} scripts/eval/run.sh base $BASE/{p['preset']} runs/{name} {paths}",
            f"BIN=target/release/kornia-slam {env} scripts/eval/run.sh head {p['preset']} runs/{name} {paths}",
            f"python3 scripts/eval/score.py runs/{name}/base_* > {name}-base.jsonl",
            f"python3 scripts/eval/score.py runs/{name}/head_* > {name}-head.jsonl"]


def lamaria_commands(name, p, tier, seqs):
    # Each arm runs its own tree's reproduce.sh, which resolves the Python front stages next to itself.
    cmds = [f"for s in {' '.join(seqs)}; do SEED=$SEEDS/$s.txt BIN={tree}target/release/kornia-slam "
            f"OUT=runs/{name}/{arm} {tree}scripts/lamaria/reproduce.sh $s | tail -n 1; done > {name}-{arm}.txt"
            for arm, tree in (('base', '$BASE/'), ('head', ''))]
    if tier == 'bit-identity':
        base, head = (f'runs/{name}/{arm}/{seqs[0]}/logs/offline-ba.log' for arm in ('base', 'head'))
        grep = "grep -h 'offline_ba. keyframes='"
        cmds.append(f'diff <({grep} {base}) <({grep} {head})')
    return cmds


def golden_commands(gating):
    return ['python3 .github/scripts/fetch_euroc_clip.py --from-url --out clip --frames 400 '
            '--expect .github/golden/clip.sha256',
            '.github/scripts/golden.sh $BASE . clip golden-out',
            f'GATING_ROWS="{" ".join(gating)}" python3 .github/scripts/golden_verdict.py golden-out '
            '--event pull_request --label-by none']


def plan(files, impact, code=None, defaults_change=False):
    """The plan as a dict; files: changed paths, code: see classify (None: every file is code)."""
    out, hits, golden = {'files': [], 'unmapped': [], 'pipelines': {}}, {}, []
    for path in files:
        rule, pipes, tier = classify(path, impact, code)
        out['files'].append({'path': path, 'rule': rule, 'pipelines': pipes})
        if rule is None:
            out['unmapped'].append(path)
        for name in pipes:
            hit = hits.setdefault(name, {'tier': 'bit-identity', 'files': []})
            hit['files'].append(path)
            if defaults_change or tier == 'full-ab':
                hit['tier'] = 'full-ab'
    for name, p in impact['pipelines'].items():
        if name not in hits:
            continue
        tier, euroc = hits[name]['tier'], p['check'] == 'euroc'
        # One golden run covers every EuRoC pipeline at the bit-identity tier.
        if euroc and tier == 'bit-identity':
            golden.append(p['golden_row'])
            seqs = []
        else:
            seqs = [p['bit_identity_sequence']] if tier == 'bit-identity' else list(p['sequences'])
        cmds = (euroc_commands if euroc else lamaria_commands)(name, p, tier, seqs) if seqs else []
        if seqs:
            cmds.append(f'python3 scripts/eval/verdict.py --tier {tier} --ab {name} {name}-base.* {name}-head.*')
        runs = p['runs'] if seqs else 0
        out['pipelines'][name] = {'tier': tier, 'files': hits[name]['files'], 'sequences': seqs, 'runs': runs,
                                  'wall_s': 2 * runs * sum(p['sequences'][s]['wall_s'] for s in seqs),
                                  'commands': cmds, 'note': p.get('note', '')}
    if golden:
        out['golden'] = {'gating_rows': golden, 'wall_s': impact['checks']['golden']['wall_s'],
                         'commands': golden_commands(golden)}
    tiers = [p['tier'] for p in out['pipelines'].values()]
    out['tier'] = max(tiers, key=TIERS.index) if tiers else 'none'
    out['wall_s'] = sum(p['wall_s'] for p in out['pipelines'].values()) + out.get('golden', {}).get('wall_s', 0)
    return out


def text(p):
    lines = [f"Dataset plan: tier {p['tier']}."]
    if p['unmapped']:
        lines.append('Unmapped (no dataset check in impact.toml): ' + ', '.join(p['unmapped']))
    if p['tier'] == 'none':
        lines.append('No dataset run needed.')
        return '\n'.join(lines)
    lines += [f"About {p['wall_s'] / 60:.0f} min on 2 cores, builds excluded.",
              f"Setup: git worktree add $BASE {p.get('merge_base', '<merge base>')}, release build in both trees."]
    if 'golden' in p:
        g = p['golden']
        lines += ['', f"golden fingerprint (gating rows {' '.join(g['gating_rows'])}), about {g['wall_s'] / 60:.0f} min:"]
        lines += [f'  {c}' for c in g['commands']]
    for name, q in p['pipelines'].items():
        lines += ['', f"{name}: {q['tier']}, from {', '.join(q['files'])}"]
        if q['sequences']:
            lines.append(f"  sequences {' '.join(q['sequences'])}, {q['runs']} run(s) per arm, "
                         f"about {q['wall_s'] / 60:.0f} min")
        else:
            lines.append('  covered by the golden fingerprint; on a difference, rerun with --defaults-change')
        if q.get('note'):
            lines.append(f"  note: {q['note']}")
        lines += [f'  {c}' for c in q['commands']]
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base', required=True)
    ap.add_argument('--head', default='HEAD')
    ap.add_argument('--defaults-change', action='store_true', help='the change may move default output')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--impact', default=IMPACT)
    a = ap.parse_args(argv)
    merge_base, files, code = changed(a.base, a.head)
    p = plan(files, load_impact(a.impact), code, a.defaults_change)
    p['merge_base'] = merge_base
    print(json.dumps(p, indent=1) if a.json else text(p))
    return 0


if __name__ == '__main__':
    sys.exit(main())
