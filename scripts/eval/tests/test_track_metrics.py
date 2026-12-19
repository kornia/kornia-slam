import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'track_metrics.py')

# Three frames: track 1 lives on all of them, track 2 on the first two, track 5 is born on the
# second and track 9 on the third; right matches sit 0.25 px and 0.75 px off their left rows.
TRACKS = '''# tracks
frame 100
0 1 10.0 20.0
0 2 30.0 40.0
1 1 4.0 20.25
frame 150
0 1 11.0 20.0
0 2 31.0 40.0
0 5 50.0 60.0
1 2 25.0 40.75
frame 200
0 1 12.0 20.0
0 9 70.0 80.0
frame 250
'''


class TrackMetricsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def file(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w') as f:
            f.write(text)
        return path

    def run_script(self, *paths):
        p = subprocess.run([sys.executable, SCRIPT, *paths], capture_output=True, text=True)
        return p, [json.loads(line) for line in p.stdout.splitlines()]

    def test_counts_lives_and_rows(self):
        p, [m] = self.run_script(self.file('t.txt', TRACKS))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((m['frames'], m['empty_frames']), (4, 1))
        self.assertEqual((m['left'], m['right']), (7 / 4, 2 / 4))
        self.assertEqual(m['stereo_share'], 2 / 7)
        self.assertEqual(m['new_left'], (2 + 1 + 1 + 0) / 4)
        self.assertEqual((m['track_frames_mean'], m['track_frames_median'], m['track_frames_p90']), (7 / 4, 1.5, 3))
        self.assertEqual((m['row_px_median'], m['row_px_p90']), (0.5, 0.75))

    def test_a_right_only_track_is_no_stereo_match(self):
        _, [m] = self.run_script(self.file('r.txt', 'frame 1\n0 1 1.0 2.0\n1 1 0.5 2.0\n1 7 3.0 4.0\n'))
        self.assertEqual((m['right'], m['stereo_share']), (2, 1.0))

    def test_a_bad_file_is_reported_and_exits_1_after_the_rest(self):
        good = self.file('good.txt', TRACKS)
        bad = self.file('bad.txt', 'frame 1\n0 1 2.0\n')
        repeated = self.file('rep.txt', 'frame 1\nframe 1\n')
        p, records = self.run_script(bad, good, repeated, os.path.join(self.tmp.name, 'none.txt'))
        self.assertEqual(p.returncode, 1)
        self.assertEqual([r['file'] for r in records], [bad, good, repeated, os.path.join(self.tmp.name, 'none.txt')])
        self.assertIn('bad.txt:2:', records[0]['error'])
        self.assertEqual(records[1]['frames'], 4)
        self.assertIn('repeated', records[2]['error'])
        self.assertIn('error', records[3])

    def test_a_file_that_tracks_in_refuses_is_an_error_at_its_line(self):
        cases = {
            'repeat.txt': 'frame 1\n0 1 1.0 2.0\n0 1 1.0 2.0\n',
            'order.txt': 'frame 1\n0 2 1.0 2.0\n0 1 1.0 2.0\n',
            'cameras.txt': 'frame 1\n1 1 1.0 2.0\n0 2 1.0 2.0\n',
            'third.txt': 'frame 1\n0 1 1.0 2.0\n2 1 1.0 2.0\n',
            'nan.txt': 'frame 1\n0 1 1.0 2.0\n1 1 nan 2.0\n',
            'inf.txt': 'frame 1\n0 1 1.0 2.0\n0 2 1.0 inf\n',
            'negative.txt': 'frame 1\n0 1 1.0 2.0\n0 -2 1.0 2.0\n',
            'u64.txt': 'frame 1\n0 1 1.0 2.0\n0 18446744073709551616 1.0 2.0\n',
            'i64.txt': 'frame 1\n0 1 1.0 2.0\nframe 9223372036854775808\n',
            'underscore.txt': 'frame 1\n0 1 1.0 2.0\n0 1_0 1.0 2.0\n',
            'float_underscore.txt': 'frame 1\n0 1 1.0 2.0\n0 2 1_0.5 2.0\n',
            'other_digits.txt': 'frame 1\n0 1 1.0 2.0\n0 \u0662 1.0 2.0\n',
            'minus_zero.txt': 'frame 1\n0 1 1.0 2.0\n-0 2 1.0 2.0\n',
            'tab.txt': 'frame 1\n0 1 1.0 2.0\nframe\t2\n',
        }
        for name, text in cases.items():
            with self.subTest(name):
                p, [record] = self.run_script(self.file(name, text))
                self.assertEqual(p.returncode, 1)
                self.assertEqual(set(record), {'file', 'error'})
                self.assertIn(f'{name}:3:', record['error'])

    def test_frames_count_in_stamp_order_as_tracks_in_replays_them(self):
        in_order = 'frame 1\n0 1 1.0 2.0\nframe 2\n0 2 1.0 2.0\nframe 3\n0 1 1.0 2.0\n'
        shuffled = 'frame 1\n0 1 1.0 2.0\nframe 3\n0 1 1.0 2.0\nframe 2\n0 2 1.0 2.0\n'
        _, [a] = self.run_script(self.file('in_order.txt', in_order))
        _, [b] = self.run_script(self.file('shuffled.txt', shuffled))
        del a['file'], b['file']
        self.assertEqual(a, b)
        self.assertEqual(a['new_left'], 1.0)

    def test_the_largest_stamp_and_track_are_read(self):
        p, [m] = self.run_script(self.file('max.txt', 'frame 9223372036854775807\n0 18446744073709551615 1.0 2.0\n'))
        self.assertEqual((p.returncode, m['frames'], m['left']), (0, 1, 1.0))


if __name__ == '__main__':
    unittest.main()
