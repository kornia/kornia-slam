import json
import os
import subprocess
import sys
import tempfile
import unittest

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EVAL)
import plan  # noqa: E402

PLAN = os.path.join(EVAL, 'plan.py')

# Changed files of earlier pull requests, from `gh pr view <n> --json files`.
PRESET_CHANGE = ['configs/euroc-stereo-imu-loop.ron']
SRC = 'crates/kornia-slam/src/'
DEPENDENCY_BUMP = ['Cargo.lock', 'Cargo.toml'] + [SRC + f for f in (
    'loop_closure/tests.rs', 'loop_closure/verification.rs', 'mapping/ba/tests/bundle_adjustment.rs',
    'mapping/ba/tests/reduced_system.rs', 'system/validation.rs', 'tracking/relocalization.rs')]
OFFLINE_EDGES = ([f'apps/kornia-slam-app/src/{f}.rs' for f in ('main', 'npz', 'session', 'session_build')]
                 + [f'{SRC}mapping/global_vi_ba/{f}.rs' for f in ('mod', 'problem', 'reduced', 'report', 'revisit', 'tests')]
                 + [SRC + f for f in ('mapping/session.rs', 'system/mod.rs', 'system/validation.rs')])
DOCS_ONLY = ['STATUS.md', 'docs/img/status/paced11.png', 'scripts/eval/README.md']


class ImpactTest(unittest.TestCase):
    def test_rules_name_known_pipelines_and_bands_have_provenance(self):
        impact = plan.load_impact()
        for rule in impact['rule']:
            self.assertTrue(set(rule['pipelines']) <= set(impact['pipelines']), rule['name'])
        for name, p in impact['pipelines'].items():
            self.assertTrue(p['measured_on'], name)
            self.assertGreaterEqual(len(p['sequences']), 4, name)
            for seq, s in p['sequences'].items():
                self.assertGreaterEqual(s['band'], p['floor'], seq)
                self.assertGreater(s['wall_s'], 0, seq)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.impact = plan.load_impact()

    def plan(self, files, **kw):
        return plan.plan(files, self.impact, **kw)

    def test_preset_change_is_full_ab_of_its_pipeline(self):
        p = self.plan(PRESET_CHANGE)
        self.assertEqual(set(p['pipelines']), {'slam'})
        slam = p['pipelines']['slam']
        self.assertEqual((p['tier'], slam['tier'], slam['runs']), ('full-ab', 'full-ab', 3))
        self.assertEqual(slam['sequences'], ['MH_01_easy', 'MH_04_difficult', 'V1_03_difficult', 'V2_03_difficult'])
        self.assertTrue(any('PACE=app' in c and 'run.sh base $BASE/configs/euroc-stereo-imu-loop.ron' in c
                            for c in slam['commands']))
        self.assertNotIn('golden', p)

    def test_dependency_bump_checks_every_pipeline_bit_identity_first(self):
        p = self.plan(DEPENDENCY_BUMP)
        self.assertEqual(set(p['pipelines']), {'vio', 'slam', 'lamaria-offline'})
        self.assertEqual(p['tier'], 'bit-identity')
        self.assertEqual(p['golden']['gating_rows'], ['vio', 'orb'])
        lamaria = p['pipelines']['lamaria-offline']
        self.assertEqual(lamaria['sequences'], ['R_11_5cp'])
        tests = [f for f in p['files'] if 'tests' in f['path']]
        self.assertTrue(tests and all(not f['pipelines'] for f in tests))

    def test_offline_change_runs_lamaria(self):
        p = self.plan(OFFLINE_EDGES)
        self.assertIn('lamaria-offline', p['pipelines'])
        self.assertIn('crates/kornia-slam/src/mapping/global_vi_ba/revisit.rs',
                      p['pipelines']['lamaria-offline']['files'])
        full = self.plan(OFFLINE_EDGES, defaults_change=True)['pipelines']['lamaria-offline']
        self.assertEqual((full['tier'], len(full['sequences']), full['runs']), ('full-ab', 4, 1))
        base_cmd, head_cmd = full['commands'][:2]
        self.assertIn('$BASE/scripts/lamaria/reproduce.sh', base_cmd)
        self.assertIn('BIN=$BASE/target/release/kornia-slam', base_cmd)
        self.assertNotIn('$BASE', head_cmd)

    def test_docs_only_needs_no_run(self):
        p = self.plan(DOCS_ONLY)
        self.assertEqual((p['tier'], p['pipelines'], p['wall_s']), ('none', {}, 0))
        self.assertIn('No dataset run needed.', plan.text(p))

    def test_comment_only_rust_change_maps_to_none(self):
        f = SRC + 'odometry/solve.rs'
        self.assertEqual(self.plan([f], code=set())['tier'], 'none')
        self.assertEqual(set(self.plan([f], code={f})['pipelines']), {'vio'})

    def test_unmatched_file_is_listed(self):
        p = self.plan(['configs/uvc.ron'])
        self.assertEqual((p['tier'], p['unmapped']), ('none', ['configs/uvc.ron']))


class PlanCliTest(unittest.TestCase):
    """plan.py on a scratch repository: reads the diff and skips comment-only Rust edits."""

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=self.repo.name,
                       check=True, capture_output=True)

    def commit(self, body, *args):
        with open(self.src, 'w') as f:
            f.write(f'fn f() -> u32 {{\n    {body}\n}}\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'x', *args)

    def setUp(self):
        self.repo = tempfile.TemporaryDirectory()
        self.addCleanup(self.repo.cleanup)
        self.src = os.path.join(self.repo.name, SRC, 'odometry/solve.rs')
        os.makedirs(os.path.dirname(self.src))
        self.git('init', '-q', '-b', 'main')
        self.commit('1')
        self.git('checkout', '-qb', 'feature')

    def run_plan(self):
        p = subprocess.run([sys.executable, PLAN, '--base', 'main', '--json'], cwd=self.repo.name,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_comment_edit_then_code_edit(self):
        self.commit('// why\n    1')
        self.assertEqual(self.run_plan()['tier'], 'none')
        self.commit('2')
        p = self.run_plan()
        self.assertEqual((p['tier'], list(p['pipelines'])), ('bit-identity', ['vio']))

    def test_rust_file_with_a_quoted_path_counts_as_code(self):
        # git quotes this header path, so its lines are never read as comments.
        path = os.path.join(os.path.dirname(self.src), 'a"b.rs')
        with open(path, 'w') as f:
            f.write('// only a comment\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'x')
        p = self.run_plan()
        self.assertEqual((p['tier'], list(p['pipelines'])), ('bit-identity', ['vio']))

    def test_rust_file_git_reads_as_binary_counts_as_code(self):
        # A NUL byte makes git treat the file as binary, so no patch line is ever read.
        with open(self.src, 'w') as f:
            f.write('fn f() -> u32 {\n    // \0\n    2\n}\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'x')
        p = self.run_plan()
        self.assertEqual((p['tier'], list(p['pipelines'])), ('bit-identity', ['vio']))


if __name__ == '__main__':
    unittest.main()
