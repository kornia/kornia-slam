#!/usr/bin/env python3
"""Flag short-lived review and experiment IDs in Rust and RON comments."""

import os
import re
import subprocess
from pathlib import Path

REVIEW_ID = re.compile(r"\b(R[0-9]{1,3}|T[0-9][a-c]?|A[0-9]|G[0-9]{1,3}|card [A-Z0-9]|lane [A-Z]|pr180)\b")
# Skip literals so that, for example, a URL or a quoted '/*' cannot start a comment.
# Read names and lifetimes whole, so that a final r cannot start a raw string.
# Outside ASCII, every character but Rust's white space (Pattern_White_Space) can be part of one.
TOKEN = re.compile(
    r'''[bc]?r(?P<hashes>#{0,255})".*?"(?P=hashes)'''
    r'|"(?:[^"\\]|\\.)*"'
    r"|'(?:[^'\\\n]|\\.[^'\n]*)'"
    r"|'?(?:r#)?[\w\u0086-\u200d\u2010-\u2027\u202a-\U0010ffff]+"
    r"|//[^\n]*|/\*",
    re.DOTALL,
)
DELIMITER = re.compile(r"/\*|\*/")


def review_ids(text):
    """Yield (line number, ID) in source order, including nested block comments."""
    pos = 0
    while token := TOKEN.search(text, pos):
        pos = token.end()
        if token[0] == "/*":
            depth = 1
            for mark in DELIMITER.finditer(text, pos):
                depth += 1 if mark[0] == "/*" else -1
                if not depth:
                    pos = mark.end()
                    break
            else:
                pos = len(text)
        elif not token[0].startswith("//"):
            continue
        for match in REVIEW_ID.finditer(text, token.start(), pos):
            yield text.count("\n", 0, match.start()) + 1, match[0]


def main():
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "crates", "apps", "configs"])
    failed = False
    for name in paths.split(b"\0")[:-1]:
        path = Path(os.fsdecode(name))
        if path.suffix not in (".rs", ".ron"):
            continue
        for line, review_id in review_ids(path.read_text(encoding="utf-8", errors="replace")):
            print(f"{path}:{line}: remove review ID {review_id} and keep the reason")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
