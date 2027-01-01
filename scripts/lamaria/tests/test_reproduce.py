import os
import stat
import subprocess
import tempfile
import unittest

LAMARIA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(LAMARIA, 'reproduce.sh')
TEMPLATE = os.path.join(LAMARIA, 'offline-ba.ron.in')

# Stands in for both Pythons: records `<script> <args>` and writes the file the real script would write.
PY_STUB = '''#!/bin/bash
[ "$1" = -I ] && shift
script=$(basename "$1"); shift
echo "$script $*" >> "$STUB_CALLS"
[ "${STUB_FAIL:-}" = "$script" ] && { echo "boom" >&2; exit 4; }
text=done; [ "${STUB_PARTIAL:-}" = "$script" ] && text=partial
case $script in
  frontend.py) echo $text > "$4.tracks.npz"; echo $text > "$4.desc.npz" ;;
  revisit.py) echo $text > "$3.npz" ;;
  pgo.py|npz_extra_tracks.py) echo $text > "$4" ;;
esac
[ $text = done ] || exit 4
'''

# Stands in for the app: records its subcommand and writes the output path it is given.
BIN_STUB = '''#!/bin/bash
echo "bin $*" >> "$STUB_CALLS"
text=done; [[ " $* " = *" ${STUB_PARTIAL:-none} "* ]] && text=partial
while [ $# -gt 0 ]; do
  case $1 in --out|--trajectory-out) echo $text > "$2"; shift ;; esac
  shift
done
[ $text = done ] || exit 4
'''

CHECK_STUB = '''#!/bin/bash
echo "check $* traj=$TRAJ" >> "$STUB_CALLS"
echo "scoring"
echo "$1 0-ends cp_score=${STUB_SCORE:-12.34} frames_without_pose=0"
'''


def write_exe(path, body):
    with open(path, 'w') as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


class ReproduceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.py = os.path.join(t, 'python')
        self.bin = os.path.join(t, 'kornia-slam')
        self.check = os.path.join(t, 'check.sh')
        write_exe(self.py, PY_STUB)
        write_exe(self.bin, BIN_STUB)
        write_exe(self.check, CHECK_STUB)
        self.data = os.path.join(t, 'data')
        os.makedirs(os.path.join(self.data, 'seq_a'))
        self.seed = os.path.join(t, 'seed.txt')
        with open(self.seed, 'w') as f:
            f.write('0 0 0 0 0 0 0 1\n')
        self.out = os.path.join(t, 'out')
        with open(os.path.join(t, 'evaluate_wrt_control_points.py'), 'w') as f:
            f.write('')
        self.calls_path = os.path.join(t, 'calls')

    def tearDown(self):
        self.tmp.cleanup()

    def env(self, **over):
        e = dict(os.environ, SEED=self.seed, LAMARIA_DATA=self.data, LAMARIA_EVAL=self.tmp.name,
                 LAMARIA_PY=self.py, CV2_PY=self.py, BIN=self.bin, CHECK=self.check, OUT=self.out,
                 CPUS='0', STUB_CALLS=self.calls_path)
        e.pop('RAW', None)
        e.pop('STUB_FAIL', None)
        e.pop('STUB_SCORE', None)
        e.update(over)
        return {k: v for k, v in e.items() if v is not None}

    def run_sh(self, seq='seq_a', **over):
        return subprocess.run(['bash', SCRIPT, seq], env=self.env(**over), capture_output=True, text=True)

    def calls(self):
        if not os.path.exists(self.calls_path):
            return []
        with open(self.calls_path) as f:
            return f.read().splitlines()

    def test_each_required_variable_stops_with_its_name(self):
        for name in ('SEED', 'LAMARIA_DATA', 'LAMARIA_EVAL', 'LAMARIA_PY', 'CV2_PY'):
            r = self.run_sh(**{name: None})
            self.assertEqual(r.returncode, 2, name)
            self.assertIn(f'set {name}', r.stderr)
        self.assertEqual(self.calls(), [])

    def test_missing_files_and_tools_stop_before_any_stage(self):
        cases = {'BIN': 'BIN', 'SEED': 'SEED', 'CV2_PY': 'not executable', 'LAMARIA_EVAL': 'evaluator'}
        for name, message in cases.items():
            r = self.run_sh(**{name: os.path.join(self.tmp.name, 'absent')})
            self.assertEqual(r.returncode, 2, name)
            self.assertIn(message, r.stderr)
        r = self.run_sh(seq='seq_missing')
        self.assertEqual(r.returncode, 2)
        self.assertIn('sequence folder', r.stderr)
        self.assertEqual(self.calls(), [])

    def test_runs_the_stages_in_order_and_prints_the_check_line_last(self):
        r = self.run_sh()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[-1], 'seq_a 0-ends cp_score=12.34 frames_without_pose=0')
        subcommands = ('session-build', 'offline-ba', 'densify')
        steps = [next(w for w in c.split() if w in subcommands) if c.startswith('bin') else c.split()[0]
                 for c in self.calls()]
        self.assertEqual(steps, ['frontend.py', 'revisit.py', 'pgo.py', 'session-build', 'offline-ba',
                                 'densify', 'check'])
        o = os.path.join(self.out, 'seq_a')
        session = next(c for c in self.calls() if 'session-build' in c)
        self.assertIn(f'--revisit {o}/revisit.npz', session)
        self.assertIn(f'--poses {o}/pgo.kf.txt', session)
        self.assertIn('--no-orb --sift-tracks ', session)
        self.assertNotIn('--extra-tracks', session)
        densify = next(c for c in self.calls() if ' densify ' in c)
        self.assertIn(f'--frames {self.seed}', densify)
        self.assertIn(f'traj={o}/traj.txt', self.calls()[-1])

    def test_template_is_filled_in(self):
        self.assertEqual(self.run_sh().returncode, 0)
        with open(os.path.join(self.out, 'seq_a', 'run.ron')) as f:
            ron = f.read()
        self.assertNotIn('@', ''.join(line for line in ron.splitlines() if not line.startswith('//')))
        self.assertIn('raw_fisheye_noise: false', ron)
        self.assertIn(f'data: "{self.data}/seq_a/asl/seq_a"', ron)
        with open(TEMPLATE) as f:
            self.assertIn('revisit_edges: Some(', f.read())

    def test_raw_solves_on_the_raw_tracks_with_the_fisheye_noise(self):
        r = self.run_sh(RAW='1')
        self.assertEqual(r.returncode, 2)
        self.assertIn('raw keyframe images', r.stderr)
        cam = os.path.join(self.data, 'seq_a', 'asl_raw', 'seq_a', 'aria', 'cam1')
        os.makedirs(cam)
        with open(os.path.join(cam, 'data.csv'), 'w') as f:
            f.write('0,0.png\n')
        o = os.path.join(self.out, 'seq_a')
        os.makedirs(o)
        with open(os.path.join(o, 'tracks.txt'), 'w') as f:
            f.write('copied from a crop run\n')
        r = self.run_sh(RAW='1')
        self.assertEqual(r.returncode, 0, r.stderr)
        fronts = [c for c in self.calls() if c.startswith('frontend.py')]
        self.assertEqual([c.endswith('--raw') for c in fronts], [False, True])
        tracks = next(c for c in self.calls() if c.startswith('npz_extra_tracks.py'))
        self.assertIn(f'{o}/raw {o}/raw.tracks.txt.part', tracks)
        self.assertIn(f'--extra-tracks {o}/raw.tracks.txt', next(c for c in self.calls() if 'session-build' in c))
        with open(os.path.join(o, 'raw_mode')) as f:
            self.assertEqual(f.read(), '1\n')
        self.assertIn(f'{o}/front ', next(c for c in self.calls() if c.startswith('revisit.py')))
        with open(os.path.join(o, 'run.ron')) as f:
            self.assertIn('raw_fisheye_noise: true', f.read())
        # With its tracks done, the run resumes without the raw images; without them it does not.
        os.remove(os.path.join(cam, 'data.csv'))
        os.remove(os.path.join(o, 'kf.txt'))
        r = self.run_sh(RAW='1')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('stage offline-ba wall', r.stdout)
        os.remove(os.path.join(o, 'raw.tracks.npz'))
        self.assertIn('raw keyframe images', self.run_sh(RAW='1').stderr)
        r = self.run_sh()
        self.assertEqual(r.returncode, 2)
        self.assertIn('track source', r.stderr)

    def test_a_config_whose_noise_does_not_fit_the_tracks_is_refused(self):
        cam = os.path.join(self.data, 'seq_a', 'asl_raw', 'seq_a', 'aria', 'cam1')
        os.makedirs(cam)
        with open(os.path.join(cam, 'data.csv'), 'w') as f:
            f.write('0,0.png\n')
        config = os.path.join(self.tmp.name, 'custom.ron.in')
        with open(TEMPLATE) as f:
            template = f.read()
        line = 'raw_fisheye_noise: @RAW@,'
        self.assertEqual(template.count(line), 1)
        for text, raw, code in ((line, '1', 0), (line, '0', 0), ('', '0', 0), ('', '1', 2), (line, 'yes', 2),
                                (f'// {line}', '1', 2), (f'/*\n{line}\n*/', '1', 2), (f'{line} {line}', '1', 2),
                                ('raw_fisheye_noise: false,', '1', 2), ('raw_fisheye_noise: true,', '0', 2),
                                ('raw_fisheye_noise:\ttrue,', '0', 2), ('raw_fisheye_noise\n: true,', '0', 2),
                                ('/* https://a.b */\nraw_fisheye_noise: true, /* raw */', '0', 2)):
            with open(config, 'w') as f:
                f.write(template.replace(line, text))
            out = tempfile.mkdtemp(dir=self.tmp.name)
            r = self.run_sh(RAW=raw, CONFIG=config, OUT=out)
            self.assertEqual(r.returncode, code, (text, raw, r.stderr))
            if code:
                self.assertIn('RAW must be 0 or 1' if raw == 'yes' else 'must have raw_fisheye_noise once', r.stderr)
                self.assertEqual(os.listdir(out), [])
            else:
                self.assertEqual(self.run_sh(RAW=raw, CONFIG=config, OUT=out).returncode, 0, (text, raw, 'resume'))

    def test_both_modes_refuse_a_folder_from_before_the_setting(self):
        cam = os.path.join(self.data, 'seq_a', 'asl_raw', 'seq_a', 'aria', 'cam1')
        os.makedirs(cam)
        with open(os.path.join(cam, 'data.csv'), 'w') as f:
            f.write('0,0.png\n')
        self.assertEqual(self.run_sh().returncode, 0)
        os.remove(os.path.join(self.out, 'seq_a', 'raw_mode'))
        r = self.run_sh(RAW='1')
        self.assertEqual(r.returncode, 2)
        self.assertIn('track source', r.stderr)
        self.assertEqual(self.run_sh().returncode, 2)

    def test_crop_refuses_a_session_from_python_tracks_before_scoring(self):
        self.assertEqual(self.run_sh().returncode, 0)
        os.remove(self.calls_path)
        mode = os.path.join(self.out, 'seq_a', 'raw_mode')
        with open(mode, 'w') as f:
            f.write('0\n')  # The old crop script used --extra-tracks.
        r = self.run_sh()
        self.assertEqual(r.returncode, 2)
        self.assertIn('use another OUT', r.stderr)
        self.assertEqual(self.calls(), [])
        with open(mode) as f:
            self.assertEqual(f.read(), '0\n')

    def test_unmarked_dependent_outputs_are_never_adopted(self):
        for product in ('session.cbor', 'kf.txt', 'traj.txt'):
            with self.subTest(product=product):
                out = tempfile.mkdtemp(dir=self.tmp.name)
                os.mkdir(os.path.join(out, 'seq_a'))
                with open(os.path.join(out, 'seq_a', product), 'w') as f:
                    f.write('old run\n')
                self.assertEqual(self.run_sh(OUT=out).returncode, 2)
                self.assertEqual(self.calls(), [])

    def test_a_second_run_resumes_from_the_existing_outputs(self):
        self.assertEqual(self.run_sh().returncode, 0)
        os.remove(self.calls_path)
        r = self.run_sh()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len([c for c in self.calls() if not c.startswith('check')]), 0)
        self.assertEqual(r.stdout.count('skipped'), 6)

    def test_a_second_run_leaves_the_raw_mode_alone(self):
        self.assertEqual(self.run_sh().returncode, 0)
        mode = os.path.join(self.out, 'seq_a', 'raw_mode')
        # Older scripts accept 0 for Python crops and 1 for raw tracks.
        with open(mode) as f:
            self.assertEqual(f.read(), 'sift\n')
        before = os.stat(mode)
        self.assertEqual(self.run_sh().returncode, 0)
        after = os.stat(mode)
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))
        self.assertFalse(os.path.exists(mode + '.part'))

    def test_a_failed_stage_stops_the_chain(self):
        r = self.run_sh(STUB_FAIL='pgo.py')
        self.assertEqual(r.returncode, 1)
        self.assertIn('stage pgo failed', r.stderr)
        self.assertFalse(any(c.startswith('bin') for c in self.calls()))


    def test_relative_paths_are_made_absolute(self):
        r = subprocess.run(['bash', SCRIPT, 'seq_a'], env=self.env(LAMARIA_DATA='data', SEED='seed.txt', OUT='out'),
                           capture_output=True, text=True, cwd=self.tmp.name)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.out, 'seq_a', 'run.ron')) as f:
            self.assertIn(f'data: "{self.data}/seq_a/asl/seq_a"', f.read())
        o = os.path.join(self.out, 'seq_a')
        self.assertIn(f'traj={o}/traj.txt', self.calls()[-1])
        self.assertIn(f'--frames {self.seed}', next(c for c in self.calls() if ' densify ' in c))

    def test_a_data_root_with_a_placeholder_in_its_name_is_kept(self):
        data = os.path.join(self.tmp.name, 'x@RAW@@SEQ@')
        os.makedirs(os.path.join(data, 'seq_a'))
        self.assertEqual(self.run_sh(LAMARIA_DATA=data).returncode, 0)
        with open(os.path.join(self.out, 'seq_a', 'run.ron')) as f:
            self.assertIn(f'data: "{data}/seq_a/asl/seq_a"', f.read())

    def test_a_data_root_that_breaks_the_template_is_refused(self):
        bad = os.path.join(self.tmp.name, 'a&b')
        os.makedirs(os.path.join(bad, 'seq_a'))
        r = self.run_sh(LAMARIA_DATA=bad)
        self.assertEqual(r.returncode, 2)
        self.assertIn('must not contain', r.stderr)

    def test_an_interrupted_front_end_is_rerun(self):
        o = os.path.join(self.out, 'seq_a')
        os.makedirs(o)
        with open(os.path.join(o, 'front.part.tracks.npz'), 'w') as f:
            f.write('partial')
        self.assertEqual(self.run_sh().returncode, 0)
        self.assertTrue(self.calls()[0].startswith('frontend.py'))
        self.assertTrue(os.path.exists(os.path.join(o, 'front.desc.npz')))

    def test_an_interrupted_stage_is_rerun(self):
        products = {'frontend.py': 'front.tracks.npz', 'revisit.py': 'revisit.npz', 'pgo.py': 'pgo.kf.txt',
                    'session-build': 'session.cbor', 'offline-ba': 'kf.txt', 'densify': 'traj.txt'}
        for stage, product in products.items():
            with self.subTest(stage):
                out = tempfile.mkdtemp(dir=self.tmp.name)
                product = os.path.join(out, 'seq_a', product)
                self.assertEqual(self.run_sh(OUT=out, STUB_PARTIAL=stage).returncode, 1)
                self.assertFalse(os.path.exists(product))
                self.assertEqual(self.run_sh(OUT=out).returncode, 0)
                with open(product) as f:
                    self.assertEqual(f.read(), 'done\n')
                self.assertEqual([n for n in os.listdir(os.path.join(out, 'seq_a')) if '.part' in n], [])

    def test_only_the_noise_setting_takes_the_raw_placeholder(self):
        config = os.path.join(self.tmp.name, 'custom.ron.in')
        with open(TEMPLATE) as f:
            template = f.read()
        with open(config, 'w') as f:
            f.write(template + '// "/data/@RAW@/x"\n')
        self.assertEqual(self.run_sh(CONFIG=config).returncode, 0)
        with open(os.path.join(self.out, 'seq_a', 'run.ron')) as f:
            ron = f.read()
        self.assertIn('raw_fisheye_noise: false,', ron)
        self.assertTrue(ron.endswith('// "/data/@RAW@/x"\n'))

    def test_leftovers_of_a_killed_stage_do_not_replace_finished_files(self):
        self.assertEqual(self.run_sh().returncode, 0)
        o = os.path.join(self.out, 'seq_a')
        for final, part in (('session.cbor', 'session.cbor.part'), ('front.tracks.npz', 'front.part.tracks.npz')):
            with open(os.path.join(o, part), 'w') as f:
                f.write('partial')
            self.assertEqual(self.run_sh().returncode, 0)
            with open(os.path.join(o, final)) as f:
                self.assertNotEqual(f.read(), 'partial')

    def test_a_missing_score_fails(self):
        r = self.run_sh(STUB_SCORE='FAIL')
        self.assertEqual(r.returncode, 1)
        self.assertIn('no CP score', r.stderr)


if __name__ == '__main__':
    unittest.main()
