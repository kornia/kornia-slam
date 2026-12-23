import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERDICT = os.path.join(EVAL, 'verdict.py')

# EuRoC SLAM after a dependency bump: three side-by-side runs of each binary on the noisiest
# sequence, single medians elsewhere.
SLAM_BASE = {'MH_01_easy': [0.054], 'MH_04_difficult': [0.281], 'V1_03_difficult': [0.132],
             'V2_03_difficult': [0.7335, 0.7983, 0.671]}
SLAM_HEAD = {'MH_01_easy': [0.047], 'MH_04_difficult': [0.190], 'V1_03_difficult': [0.106],
             'V2_03_difficult': [0.5323, 0.6273, 0.6328]}


def jsonl(runs, status='ok', wall=None):
    extra = {} if wall is None else {'wall': wall}
    return ''.join(json.dumps({'seq': s, 'status': status, 'traj.txt': {'ate_se3_rmse': v}, **extra}) + '\n'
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
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn('| R_11_5cp | 88.84 (1) | 88.84 (1) | +0 | 0 | inside band |', p.stdout)
        self.assertNotIn('sequence_3_17', p.stdout)
        p = self.ab('lamaria-offline', base, '', '--tier', 'bit-identity')
        self.assertIn('**FAIL** missing', self.row(p.stdout, 'R_11_5cp'))
        p = self.ab('lamaria-offline', base, 'R_11_5cp 0-ends cp_score=88.9 exit=0\n', '--tier', 'bit-identity')
        self.assertIn('**FAIL** differs', self.row(p.stdout, 'R_11_5cp'))

    def measure(self, pipeline, *texts):
        files = [self.file(f'm{i}', t) for i, t in enumerate(texts)]
        return self.verdict('--measure', pipeline, *files, '--measured-on', 'test pin')

    def test_measure_pools_series_and_floors_quiet_rows(self):
        series = {'MH_01_easy': [0.050, 0.054, 0.0505], 'MH_04_difficult': [0.20, 0.25, 0.22],
                  'V1_03_difficult': [0.10, 0.11, 0.105]}
        p = self.measure('slam', jsonl({**series, 'V2_03_difficult': SLAM_BASE['V2_03_difficult']}, wall=300),
                         jsonl({'V2_03_difficult': SLAM_HEAD['V2_03_difficult']}, wall=310))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        snippet = p.stdout[p.stdout.index('[pipelines.slam]'):]
        table = tomllib.loads(snippet)['pipelines']['slam']
        self.assertEqual(table['measured_on'], 'test pin')
        seqs = table['sequences']
        self.assertEqual(seqs['V2_03_difficult'], {'role': 'hard', 'band': 0.266, 'wall_s': 305})
        self.assertEqual(seqs['MH_01_easy']['band'], 0.005)
        self.assertEqual(seqs['MH_04_difficult']['band'], 0.05)
        self.assertIn('6 run(s), spread 0.266', p.stdout)

    def test_measure_without_enough_runs_keeps_the_band_and_fails(self):
        p = self.measure('slam', jsonl({'MH_01_easy': [0.05, 0.06], 'V2_03_difficult': [0.7, 0.8, 0.6]}))
        self.assertEqual(p.returncode, 1)
        self.assertIn('MH_01_easy: 2 run(s)', p.stdout)
        self.assertIn('needs 3 scored runs', p.stdout)
        seqs = tomllib.loads(p.stdout[p.stdout.index('[pipelines.slam]'):])['pipelines']['slam']['sequences']
        self.assertEqual(seqs['MH_01_easy']['band'], 0.0071)

    def test_measure_keeps_a_failed_run_from_a_pooled_series(self):
        good = {'MH_01_easy': [0.05, 0.06, 0.055], 'MH_04_difficult': [0.2, 0.21, 0.2],
                'V1_03_difficult': [0.1, 0.11, 0.1], 'V2_03_difficult': [0.7, 0.8, 0.6]}
        p = self.measure('slam', jsonl(good), jsonl({'MH_01_easy': [0.05, 0.06]})
                         + jsonl({'MH_01_easy': [0.01]}, 'failed'))
        self.assertEqual(p.returncode, 1)
        self.assertIn('MH_01_easy: 6 run(s), spread -', p.stdout)
        self.assertIn('a run failed', p.stdout)

    def test_measure_refuses_a_diverged_run(self):
        runs = {'MH_01_easy': [0.05, 0.06, 0.055], 'MH_04_difficult': [0.2, 0.21, 0.2],
                'V1_03_difficult': [0.1, 0.1, 75.8], 'V2_03_difficult': [0.7, 0.8, 0.6]}
        p = self.measure('slam', jsonl(runs, wall=400))
        self.assertEqual(p.returncode, 1)
        self.assertIn('a run diverged', p.stdout)
        seqs = tomllib.loads(p.stdout[p.stdout.index('[pipelines.slam]'):])['pipelines']['slam']['sequences']
        self.assertEqual(seqs['V1_03_difficult']['band'], 0.0183)

    def test_measure_deterministic_pipeline_keeps_hand_set_bands(self):
        line = '{} 0-ends cp_score={} exit=0\n'.format
        seqs = ('R_11_5cp', 'sequence_1_20', 'sequence_3_17', 'sequence_4_10')
        a = ''.join(line(s, 80) for s in seqs)
        b = ''.join(line(s, 80.5 if s == 'sequence_3_17' else 80) for s in seqs)
        p = self.measure('lamaria-offline', a, b)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('sequence_3_17: 2 run(s), spread 0.5', p.stdout)
        self.assertIn('NOT deterministic', p.stdout)
        out = tomllib.loads(p.stdout[p.stdout.index('[pipelines.lamaria-offline]'):])
        self.assertEqual(out['pipelines']['lamaria-offline']['sequences']['sequence_3_17']['band'], 10)

    def test_ceil_sig(self):
        sys.path.insert(0, EVAL)
        from verdict import ceil_sig
        self.assertEqual([ceil_sig(x) for x in (0, 0.3331, 0.0077, 0.004, 0.7983 - 0.5323, 12.31)],
                         [0, 0.334, 0.0077, 0.004, 0.266, 12.4])


if __name__ == '__main__':
    unittest.main()
