import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import synth

ROOT = Path(__file__).resolve().parents[3]
CHECK = ROOT / 'scripts/eval/check-euroc.sh'
PRESET = ROOT / 'configs/euroc-stereo-imu-vio.ron'
SEQS = ('MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'V1_02_medium')

# Stand in for the binary only. Use the real config generator, runner and trajectory scorer.
STUB = '''#!/bin/bash
if [ "$1" = --help ]; then echo --trajectory-out; exit 0; fi
set -eu
test "$3" = --no-tui
test "$4" = --trajectory-out
grep 'data: ' "$2" >> "$FIXTURE/calls"
if grep 'imu_noise: Explicit' "$2" >> "$FIXTURE/noise"; then
  cp "$FIXTURE/twin.txt" "$5"
else
  cp "$FIXTURE/base.txt" "$5"
fi
'''


class CheckEurocTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        app = self.root / 'app'
        app.write_text(STUB)
        app.chmod(0o755)
        self.env = dict(os.environ, EUROC_ROOT=str(self.root), FIXTURE=str(self.root), BIN=str(app), CPUS='')
        for seq in SEQS:
            synth.make_sequence(self.root / seq, 120)
        # SE(3) alignment removes the centroid shift, leaving scale error times the RMS radius.
        poses = synth.poses(120)
        radius = np.linalg.norm(np.std([p for _, p in poses], axis=0))
        for name, delta in [('base', 0.01), ('twin', 0.03)]:
            scaled = [(r, p * (1 + delta / radius)) for r, p in poses]
            synth.write_tum(self.root / f'{name}.txt', synth.stamps(120), scaled)

    def check(self, preset=PRESET, arm='trial'):
        return subprocess.run(['bash', CHECK, arm, preset], env=self.env, capture_output=True, text=True)

    def test_paired_screen(self):
        self.env.update(RUNS='3', START_FRAME='9', MAX_FRAMES='2', PACE='timestamps', KNOBS='unused: true,')
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / 'calls').read_text()
        self.assertEqual(calls.count('start_frame: 0, max_frames: 0'), 8)
        for seq in SEQS:
            self.assertEqual(calls.count(seq), 2)
        twin = (self.root / 'noise').read_text()
        # Explicit wraps a noise record. A single pair of parentheses fails the RON parser.
        record = ('Explicit((gyro_noise: 1.6968e-4, accel_noise: 2.02e-3, '
                  'gyro_bias_noise: 1.9393e-5, accel_bias_noise: 3.0e-3))')
        self.assertEqual(twin.count(record), 4)
        self.assertIn('trial sum 0.0400', result.stdout)
        self.assertIn('twin sum 0.1200', result.stdout)
        self.assertIn('difference 0.0800', result.stdout)
        self.assertIn('0.05', result.stdout)

    def test_unscored_twin_is_not_a_zero(self):
        (self.root / 'twin.txt').write_text('')
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('trial-twin', result.stderr)
        self.assertNotIn('sum', result.stdout)

    def test_dot_prefixed_arm_is_scored(self):
        result = self.check(arm='.trial')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('.trial sum 0.0400 m | twin sum 0.1200 m', result.stdout)

    def test_non_vio_preset_fails_before_running(self):
        result = self.check(ROOT / 'configs/euroc-stereo-imu-loop.ron')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Vio', result.stderr)
        self.assertFalse((self.root / 'calls').exists())

    def test_noise_override_is_not_silently_replaced(self):
        preset = self.root / 'override.ron'
        preset.write_text(PRESET.read_text().replace('Vio(())', 'Vio((imu_noise: Rig))'))
        result = self.check(preset)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('default rig noise', result.stderr)
        self.assertFalse((self.root / 'calls').exists())

    def test_rig_calibration_can_override_the_default_noise(self):
        preset = self.root / 'calibrated.ron'
        preset.write_text(PRESET.read_text().replace('system:', 'rig_calibration: "/tmp/rig.ron",\n    system:'))
        result = self.check(preset)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('rig_calibration', result.stderr)
        self.assertFalse((self.root / 'calls').exists())
