"""Regression tests for the review-id check in Rust Lint."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import check_review_ids
from check_review_ids import review_ids


class ReviewIds(unittest.TestCase):
    def test_line_and_block_comments(self):
        text = """fn f() {} // R12
/* T1a */ let g = 0; /* A2 */
/**
 * G100
 * /* card B */ lane C
 */
/// pr180"""
        self.assertEqual(list(review_ids(text)), [
            (1, "R12"), (2, "T1a"), (2, "A2"), (4, "G100"),
            (5, "card B"), (5, "lane C"), (7, "pr180"),
        ])

    def test_literals_and_code_are_not_comments(self):
        text = r'''
let R1 = 0;
let quote = '"';
let bytes = b"\" // T2";
let raw = br##"/* A1 */ "# // G3
pr180"##; // R3
(name: "https://example.org/G5",) /* A4 */
'''
        self.assertEqual(list(review_ids(text)), [(6, "R3"), (7, "A4")])

    def test_r_before_a_quote_is_not_always_a_raw_string(self):
        # A lifetime or a plain or raw identifier ending in r, then an ordinary string with an escaped quote.
        # Rust names may hold combining marks, which \w does not match.
        for prefix in ("'r", "color", "r#r", "'a\u0301r"):
            text = f'm!({prefix}"\\""); // R42\nlet s = "x";'
            self.assertEqual(list(review_ids(text)), [(1, "R42")], text)

    def test_raw_string_after_unicode_white_space(self):
        # Rust's white space outside ASCII ends a name, so the r after it starts a raw string.
        for space in "\u0085\u200e\u200f\u2028\u2029":
            text = f'm!(a{space}r#"inside " // R42\nend"#); // T2'
            self.assertEqual(list(review_ids(text)), [(2, "T2")], ascii(space))

    def test_raw_string_after_a_hash(self):
        # In a macro a raw string may follow '#' directly. Its text is no comment, and it ends at its own quote.
        text = 'm!(#r#"inside " // R42\nend"#); // T2'
        self.assertEqual(list(review_ids(text)), [(2, "T2")])

    def test_escaped_char_literals(self):
        for char in (r"'\''", r"'\\'", r"'\x22'", r"'\u{22}'"):
            text = f"[{char},'\"']; // R42\nlet s = \"x\";"
            self.assertEqual(list(review_ids(text)), [(1, "R42")], text)

    def test_delimiters_inside_comments(self):
        text = '// /* R1\n/* " // T2 */ G3 /* R4 */'
        self.assertEqual(list(review_ids(text)), [(1, "R1"), (2, "T2"), (2, "R4")])

    def test_only_tracked_inputs_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            for name in ("apps/code.rs", "configs/rig.ron", "crates/notes.md", "other/file.rs"):
                path = root / name
                path.parent.mkdir()
                path.write_text("/*\n R42\n*/", encoding="utf-8")
            # Markdown has no such comments: a glob or a URL in it opens nothing.
            (root / "crates/notes.md").write_text("crates/* has R1, see https://example.org/T1")
            subprocess.run(["git", "add", "configs", "crates", "other"], cwd=root, check=True)
            run = subprocess.run([sys.executable, check_review_ids.__file__], cwd=root,
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 1)
            self.assertEqual(len(run.stdout.splitlines()), 1)
            self.assertIn(f"{Path('configs/rig.ron')}:2:", run.stdout)
            self.assertIn("R42", run.stdout)

    def test_id_boundaries(self):
        text = "/* R1000 ART1 T0d G2_x pr1800 lane AA card 12 */"
        self.assertEqual(list(review_ids(text)), [])
