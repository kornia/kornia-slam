import json
import os
import subprocess
import sys
import tempfile
import unittest

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERDICT = os.path.join(EVAL, 'verdict.py')

# EuRoC SLAM after a dependency bump: three side-by-side runs of each binary on the noisiest
# sequence, single medians elsewhere.
SLAM_BASE = {'MH_01_easy': [0.054], 'MH_04_difficult': [0.281], 'V1_03_difficult': [0.132],
             'V2_03_difficult': [0.7335, 0.7983, 0.671]}
SLAM_HEAD = {'MH_01_easy': [0.047], 'MH_04_difficult': [0.190], 'V1_03_difficult': [0.106],
             'V2_03_difficult': [0.5323, 0.6273, 0.6328]}


def jsonl(runs, status='ok'):
    return ''.join(json.dumps({'seq': s, 'status': status, 'traj.txt': {'ate_se3_rmse': v}}) + '\n'
                   for s, vs in runs.items() for v in vs)


class VerdictTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def file(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w') as f:
            f.write(text)
        return path

    def verdict(self, *args):
        return subprocess.run([sys.executable, VERDICT, *args], capture_output=True, text=True)

    def ab(self, pipeline, base, head, *args):
        return self.verdict(*args, '--ab', pipeline, self.file('b', base), self.file('h', head))

    def row(self, out, seq):
        return next(line for line in out.splitlines() if line.startswith(f'| {seq} |'))

    def test_noisy_row_inside_its_band_and_no_other_row_outside(self):
        p = self.ab('slam', jsonl(SLAM_BASE), jsonl(SLAM_HEAD))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(p.stdout.startswith('## Dataset A/B'))
        row = self.row(p.stdout, 'V2_03_difficult')
        self.assertIn('| 0.7335 (3) | 0.6273 (3) | -0.1062 | 0.3331 | inside band |', row)
        self.assertNotIn('FAIL', p.stdout)
        self.assertIn('better, outside band', self.row(p.stdout, 'MH_04_difficult'))

    def test_worse_outside_band_fails(self):
        head = {**SLAM_HEAD, 'V2_03_difficult': [1.2, 1.1, 1.3]}
        p = self.ab('slam', jsonl(SLAM_BASE), jsonl(head))
        self.assertEqual(p.returncode, 1)
        self.assertIn('**FAIL** worse, outside band', self.row(p.stdout, 'V2_03_difficult'))

    def test_missing_sequence_and_failed_runs_fail(self):
        head = {k: v for k, v in SLAM_HEAD.items() if k != 'MH_01_easy'}
        p = self.ab('slam', jsonl(SLAM_BASE), jsonl(head) + jsonl({'MH_01_easy': [0.01]}, 'failed'))
        self.assertEqual(p.returncode, 1)
        self.assertIn('**FAIL** missing', self.row(p.stdout, 'MH_01_easy'))

    def test_cp_lines_higher_is_better_and_crash_fails(self):
        line = '{} 0-ends cp_score={} cps=5 exit=0 wall=1s\n'.format
        base = ''.join(line(s, 80) for s in ('R_11_5cp', 'sequence_1_20', 'sequence_3_17', 'sequence_4_10'))
        head = line('R_11_5cp', 78.5) + line('sequence_1_20', 77) + line('sequence_3_17', 71) + line('sequence_4_10', 'CRASH')
        p = self.ab('lamaria-offline', base, head)
        self.assertEqual(p.returncode, 1)
        self.assertIn('| inside band |', self.row(p.stdout, 'R_11_5cp'))
        self.assertIn('**FAIL** worse, outside band', self.row(p.stdout, 'sequence_1_20'))
        self.assertIn('| inside band |', self.row(p.stdout, 'sequence_3_17'))
        self.assertIn('**FAIL** no score', self.row(p.stdout, 'sequence_4_10'))

    def test_bit_identity_fails_on_any_difference(self):
        base = 'R_11_5cp 0-ends cp_score=88.8405 exit=0\n'
        p = self.ab('lamaria-offline', base, base, '--tier', 'bit-identity')
        self.assertIn('| R_11_5cp | 88.84 (1) | 88.84 (1) | +0 | 0 | inside band |', p.stdout)
        p = self.ab('lamaria-offline', base, 'R_11_5cp 0-ends cp_score=88.9 exit=0\n', '--tier', 'bit-identity')
        self.assertIn('**FAIL** differs', self.row(p.stdout, 'R_11_5cp'))

if __name__ == '__main__':
    unittest.main()
