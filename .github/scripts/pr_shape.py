#!/usr/bin/env python3
"""Pull-request shape gates: size, new dependencies, benchmarks for hot paths.

usage: pr_shape.py --config .github/pr-shape.json --base SHA --head SHA
                   [--labels a,b] [--body-file PATH] [--check size|deps|bench|all]

- size:  changed lines (added + deleted) outside the excluded paths must stay under
         `size.max_changed_lines`. Above it, the report groups the changes by module so the
         work can be split into stacked pull requests.
- deps:  no dependency name may appear in any Cargo.toml that no Cargo.toml had at the base.
- bench: a change to a hot path (outside `bench.exclude`) must change a bench, or carry a non-empty section headed
         `bench.body_heading` in the pull-request body.

Each gate passes when the pull request carries its override label (a maintainer decision).
Prints a Markdown report; exits 1 if any gate fails. Repository-agnostic: all paths and limits
come from the config.
"""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections import defaultdict

DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def glob_regex(pattern):
    """`**` spans directories, `*` stays inside one path component."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(path, patterns):
    return any(glob_regex(p).match(path) for p in patterns)


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def numstat(base, head):
    """[(path, changed lines)] between the merge base of BASE and HEAD, and HEAD."""
    rows = []
    for line in git("diff", "--numstat", "-M", f"{base}...{head}").splitlines():
        added, deleted, path = line.split("\t", 2)
        if " => " in path:
            path = re.sub(r"\{[^{}]* => ([^{}]*)\}", r"\1", path).replace("//", "/")
            path = path.split(" => ")[-1]
        changed = 0 if added == "-" else int(added) + int(deleted)
        rows.append((path, changed))
    return rows


def module_of(path, depth=4):
    parts = path.split("/")
    return "/".join(parts[: min(depth, len(parts) - 1)]) or parts[0]


def check_size(cfg, rows, labels):
    limit, label = cfg["max_changed_lines"], cfg["override_label"]
    counted = [(p, n) for p, n in rows if n and not matches(p, cfg["exclude"])]
    total = sum(n for _, n in counted)
    ok = total <= limit or label in labels
    lines = [f"### Size: {'pass' if ok else 'FAIL'}",
             f"{total} changed lines outside the excluded paths (limit {limit})."]
    if total > limit:
        groups = defaultdict(int)
        for p, n in counted:
            groups[module_of(p)] += n
        lines += ["", "Split this into stacked pull requests, one concern each, each under the limit "
                  "and reviewable on its own. Changed lines by module, a starting point for the split:",
                  "", "| module | changed lines |", "|---|---:|"]
        lines += [f"| `{m}` | {n} |" for m, n in sorted(groups.items(), key=lambda kv: -kv[1])]
        if label in labels:
            lines += ["", f"Passed by the `{label}` label."]
        else:
            lines += ["", f"A maintainer can accept the size with the `{label}` label."]
    return ok, lines


def dep_names(manifest):
    """Dependency names a Cargo.toml declares, in every dependency table it has."""
    data = tomllib.loads(manifest)
    tables = [data.get(t, {}) for t in DEP_TABLES]
    tables.append(data.get("workspace", {}).get("dependencies", {}))
    for target in data.get("target", {}).values():
        tables += [target.get(t, {}) for t in DEP_TABLES]
    names = set()
    for table in tables:
        for key, spec in table.items():
            names.add(spec.get("package", key) if isinstance(spec, dict) else key)
    return names


def manifests_at(rev):
    paths = [p for p in git("ls-tree", "-r", "--name-only", rev).splitlines()
             if p == "Cargo.toml" or p.endswith("/Cargo.toml")]
    return {p: git("show", f"{rev}:{p}") for p in paths}


def check_deps(cfg, base, head, rows, labels):
    label = cfg["override_label"]
    if not any(p == "Cargo.toml" or p.endswith("/Cargo.toml") for p, _ in rows):
        return True, ["### Dependencies: pass", "No Cargo.toml changed."]
    merge_base = git("merge-base", base, head).strip()
    before = set().union(*(dep_names(m) for m in manifests_at(merge_base).values()))
    new = {}
    for path, text in manifests_at(head).items():
        for name in sorted(dep_names(text) - before):
            new.setdefault(name, []).append(path)
    ok = not new or label in labels
    lines = [f"### Dependencies: {'pass' if ok else 'FAIL'}"]
    if not new:
        lines.append("No new dependency.")
    else:
        lines += ["New dependencies (none of the base manifests names them):", ""]
        lines += [f"- `{n}` in {', '.join(f'`{p}`' for p in ps)}" for n, ps in sorted(new.items())]
        lines += ["", "Keep the dependency footprint low: reuse what the workspace already has. "
                  f"A maintainer approves a new dependency with the `{label}` label, after it is "
                  "discussed on the issue."]
    return ok, lines


def section(body, heading):
    """Text under `## <heading>` up to the next heading, without HTML comments."""
    m = re.search(rf"^#+\s*{re.escape(heading)}\s*$(.*?)(?=^#+\s|\Z)", body, re.M | re.S | re.I)
    if not m:
        return ""
    return re.sub(r"<!--.*?-->", "", m.group(1), flags=re.S).strip()


def check_bench(cfg, rows, labels, body):
    label, heading = cfg["override_label"], cfg["body_heading"]
    skip = cfg["bench_paths"] + cfg.get("exclude", [])
    hot = [p for p, n in rows if n and matches(p, cfg["hot_paths"]) and not matches(p, skip)]
    if not hot:
        return True, ["### Benchmarks: pass", "No hot path changed."]
    benches = [p for p, n in rows if n and matches(p, cfg["bench_paths"])]
    has_section = bool(section(body, heading))
    ok = bool(benches) or has_section or label in labels
    lines = [f"### Benchmarks: {'pass' if ok else 'FAIL'}",
             f"Hot paths changed: {', '.join(f'`{p}`' for p in hot[:10])}"
             + (f" and {len(hot) - 10} more" if len(hot) > 10 else "") + "."]
    if benches:
        lines.append(f"Bench changed: {', '.join(f'`{p}`' for p in benches)}.")
    elif has_section:
        lines.append(f"The pull-request body has a `{heading}` section.")
    elif label in labels:
        lines.append(f"Passed by the `{label}` label.")
    else:
        lines.append(f"Add or extend a bench for the changed code, or put base-vs-head numbers under a "
                     f"`## {heading}` section of the pull-request body (command, machine, before and "
                     f"after). A maintainer can waive it with the `{label}` label.")
    return ok, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--body-file")
    ap.add_argument("--check", default="all", choices=("all", "size", "deps", "bench"))
    args = ap.parse_args(argv)
    with open(args.config) as fh:
        cfg = json.load(fh)
    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    body = ""
    if args.body_file:
        with open(args.body_file) as fh:
            body = fh.read()
    rows = numstat(args.base, args.head)
    results = []
    if args.check in ("all", "size"):
        results.append(check_size(cfg["size"], rows, labels))
    if args.check in ("all", "deps"):
        results.append(check_deps(cfg["dependencies"], args.base, args.head, rows, labels))
    if args.check in ("all", "bench"):
        results.append(check_bench(cfg["bench"], rows, labels, body))
    print("\n\n".join("\n".join(lines) for _, lines in results))
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
