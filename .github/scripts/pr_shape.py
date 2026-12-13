#!/usr/bin/env python3
"""Pull-request shape gates: size, new dependencies, benchmarks for hot paths.

usage: pr_shape.py --config .github/pr-shape.json --base SHA --head SHA
                   [--labels a,b] [--body-file PATH] [--check size|deps|bench|all]

- size:  changed lines (added + deleted) outside the excluded paths must stay under
         `size.max_changed_lines`. Above it, the report groups the changes by module so the
         work can be split into stacked pull requests.
- deps:  no external dependency name (dependency and patch tables) may appear in any Cargo.toml
         that no Cargo.toml had at the base. A source change of an existing name is not checked.
- bench: a change to a hot path (outside `bench.exclude`) must change a bench in the same crate, or
         carry numbers with units under the section headed `bench.body_heading` in the body.

Each gate passes when the pull request carries its override label (a maintainer decision).
Prints a Markdown report; exits 1 if any gate fails. Repository-agnostic: all paths and limits
come from the config.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import defaultdict

# Every key ending in `dependencies`: Cargo also accepts `dev_dependencies` and `build_dependencies`.
DEP_TABLE = re.compile(r"dependencies\Z")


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


def git(*args, env=None):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True,
                          env=env).stdout


def numstat(base, head):
    """[(path, changed lines)] between the merge base of BASE and HEAD, and HEAD.

    NUL-separated (`-z`), so paths are never quoted; a rename reports its new path, and a wholly
    deleted file counts 0. Attributes come
    from the merge base, and no external diff or textconv runs, so a pull request cannot mark its
    own files binary (counted as 0 lines) through `.gitattributes`.
    """
    merge_base = git("merge-base", base, head).strip()
    env = {**os.environ, "GIT_ATTR_SOURCE": merge_base}
    args = ("-z", "-M", "--no-ext-diff", "--no-textconv", f"{merge_base}..{head}")
    deleted = set(git("diff", "--name-only", "--diff-filter=D", *args, env=env).split("\0"))
    fields = git("diff", "--numstat", *args, env=env).split("\0")
    rows, i = [], 0
    while i < len(fields) and fields[i]:
        added, deleted_lines, path = fields[i].split("\t", 2)
        if path:
            i += 1
        else:
            path = fields[i + 2]
            i += 3
        lines = 0 if added == "-" or path in deleted else int(added) + int(deleted_lines)
        rows.append((path, lines))
    return rows


def code(text):
    """A Markdown code span that a backtick in a pull-request path cannot break."""
    return "`" + text.replace("`", "'") + "`"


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
        lines += [f"| {code(m)} | {n} |" for m, n in sorted(groups.items(), key=lambda kv: -kv[1])]
        if label in labels:
            lines += ["", f"Passed by the `{label}` label."]
        else:
            lines += ["", f"A maintainer can accept the size with the `{label}` label."]
    return ok, lines


def dep_names(manifest):
    """External dependency names a Cargo.toml declares, in every dependency and patch table.

    Skipped: `workspace = true` entries (the workspace table is read itself) and `path`
    dependencies (crates of this repository). A renamed dependency counts by its `package`.
    """
    data = tomllib.loads(manifest)
    tables = [v for k, v in data.items() if DEP_TABLE.search(k)]
    tables.append(data.get("workspace", {}).get("dependencies", {}))
    for target in data.get("target", {}).values():
        tables += [v for k, v in target.items() if DEP_TABLE.search(k)]
    tables += list(data.get("patch", {}).values())
    names = set()
    for table in tables:
        for key, spec in table.items():
            if isinstance(spec, dict):
                if spec.get("workspace") or "path" in spec:
                    continue
                names.add(spec.get("package", key))
            else:
                names.add(key)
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
        lines += [f"- {code(n)} in {', '.join(code(p) for p in ps)}" for n, ps in sorted(new.items())]
        lines += ["", "Keep the dependency footprint low: reuse what the workspace already has. "
                  f"A maintainer approves a new dependency with the `{label}` label, after it is "
                  "discussed on the issue."]
    return ok, lines


NUMBER_WITH_UNIT = re.compile(
    r"\d[\d.,]*\s*(?:ns|µs|us|ms|s|%|x|×|fps|it/s|ops/s|[kMG]?B/s|[kMG]?elem/s)(?!\w)", re.I)


def crate_of(path):
    """`crates/<name>` style root: the path before `/src/` or `/benches/`."""
    m = re.match(r"(.*?)/(?:src|benches)/", path)
    return m.group(1) if m else None


def section(body, heading):
    """Text under `## <heading>` up to the next heading, without HTML comments."""
    m = re.search(rf"^#+\s*{re.escape(heading)}\s*$(.*?)(?=^#+\s|\Z)", body, re.M | re.S | re.I)
    if not m:
        return ""
    return re.sub(r"<!--.*?-->", "", m.group(1), flags=re.S).strip()


# Only `//` lines (rustdoc included) and blank lines are not code. `#` starts a Rust attribute
# and `*` a dereference or a product, so any other line counts as code: when in doubt, code.
COMMENT_OR_BLANK = re.compile(r"\s*(?://.*)?\Z")


def code_changed(base, head, path):
    """False when every changed line of PATH is blank or a `//` comment (rustdoc included)."""
    merge_base = git("merge-base", base, head).strip()
    env = {**os.environ, "GIT_ATTR_SOURCE": merge_base}
    patch = git("diff", "-U0", "--no-ext-diff", "--no-textconv", "-M", f"{merge_base}..{head}",
                "--", path, env=env)
    for line in patch.splitlines():
        if line[:1] in "+-" and not line.startswith(("+++", "---")):
            if not COMMENT_OR_BLANK.match(line[1:]):
                return True
    return False


def check_bench(cfg, rows, labels, body, base=None, head=None):
    label, heading = cfg["override_label"], cfg["body_heading"]
    skip = cfg["bench_paths"] + cfg.get("exclude", [])
    hot = [p for p, n in rows if n and matches(p, cfg["hot_paths"]) and not matches(p, skip)
           and (base is None or code_changed(base, head, p))]
    if not hot:
        return True, ["### Benchmarks: pass", "No code changed in a hot path (comments and blank lines "
                      "do not count)."]
    hot_crates = {crate_of(p) for p in hot} - {None}
    benches = [p for p, n in rows if n and matches(p, cfg["bench_paths"]) and crate_of(p) in hot_crates]
    has_section = bool(NUMBER_WITH_UNIT.search(section(body, heading)))
    ok = bool(benches) or has_section or label in labels
    lines = [f"### Benchmarks: {'pass' if ok else 'FAIL'}",
             f"Hot paths changed: {', '.join(code(p) for p in hot[:10])}"
             + (f" and {len(hot) - 10} more" if len(hot) > 10 else "") + "."]
    if benches:
        lines.append(f"Bench changed: {', '.join(code(p) for p in benches)}.")
    elif has_section:
        lines.append(f"The pull-request body has numbers under `{heading}`.")
    elif label in labels:
        lines.append(f"Passed by the `{label}` label.")
    else:
        lines.append(f"Add or extend a bench in the crate of the changed code, or put base-vs-head "
                     f"numbers with units (ms, ns, %, x, ...) under a `## {heading}` section of the "
                     f"pull-request body, with the command and the machine. A maintainer can waive it "
                     f"with the `{label}` label.")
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
        results.append(check_bench(cfg["bench"], rows, labels, body, args.base, args.head))
    print("\n\n".join("\n".join(lines) for _, lines in results))
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
