import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from servo_model import ServoParams, delayed_deadband_targets, fit, simulate  # noqa: E402

ZERO = np.zeros(1)


class ServoModelTest(unittest.TestCase):
    def test_delay_shifts_by_whole_frames(self):
        cmd = np.r_[np.zeros(5), np.ones(5)]
        tgt = delayed_deadband_targets(cmd, np.array([2]), ZERO, ZERO)[:, 0]
        self.assertEqual(int(np.argmax(tgt > 0.5)), 7)

    def test_deadband_holds_small_commands(self):
        cmd = np.array([0.0, 0.5, -0.5, 0.9, 3.0])
        tgt = delayed_deadband_targets(cmd, np.array([0]), np.array([1.0]), ZERO)[:, 0]
        np.testing.assert_array_equal(tgt, [0, 0, 0, 0, 3.0])

    def test_fit_recovers_known_params(self):
        rng = np.random.default_rng(1)
        cmd = np.repeat(rng.uniform(-30, 30, 12), 15)
        true = ServoParams(delay_frames=2, kp=300.0, damping=30.0, offset=1.5)
        state = simulate([true], cmd, 0.0)[:, 0]
        best, rms = fit([(cmd, state)], seed=0, batch=128)
        self.assertEqual(best.delay_frames, 2)
        self.assertLess(rms, 0.5)
        self.assertAlmostEqual(best.offset, 1.5, delta=0.5)


if __name__ == "__main__":
    unittest.main()
