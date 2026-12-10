import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from servo_model import ServoParams, simulate  # noqa: E402
from week2 import (JointScore, VERDICT_CONTINUE, VERDICT_STOP, baseline_rms,  # noqa: E402
                   fit_baseline_offset, refit_offset, verdict)


class Week2Test(unittest.TestCase):
    def test_refit_offset_changes_only_offset(self):
        cmd = np.repeat(np.random.default_rng(0).uniform(-30, 30, 8), 15)
        p = ServoParams(delay_frames=1, kp=400.0, damping=40.0, frictionloss=2.0, deadband=0.3, offset=0.0)
        state = simulate([ServoParams(1, 400.0, 40.0, 2.0, 0.3, 3.0)], cmd, 0.0)[:, 0]
        p2 = refit_offset(p, [(cmd, state)])
        self.assertAlmostEqual(p2.offset, 3.0, delta=0.05)
        self.assertEqual(p2.__class__(**{**p2.__dict__, "offset": 0.0}), p)

    def test_baseline_rms_zero_on_known_delay(self):
        cmd = np.sin(np.arange(60) / 5.0)
        state = np.r_[np.zeros(4), cmd[:-4]] + 1.5
        eps = [(cmd, state)]
        off = fit_baseline_offset(eps, 4)
        self.assertAlmostEqual(off, 1.5)
        self.assertAlmostEqual(baseline_rms(eps, 4, off), 0.0)
        self.assertGreater(baseline_rms(eps, 3, fit_baseline_offset(eps, 3)), 0.05)

    def test_verdict_needs_four_joints_with_ten_percent(self):
        def scores(gains):
            return [JointScore(f"j{i}", 1.0 - g, 1.0, 0.0) for i, g in enumerate(gains)]
        self.assertEqual(verdict(scores([0.11, 0.2, 0.3, 0.15, 0, 0]))["verdict"], VERDICT_CONTINUE)
        self.assertEqual(verdict(scores([0.2, 0.2, 0.2, 0.09, 0, 0.05]))["verdict"], VERDICT_STOP)


if __name__ == "__main__":
    unittest.main()
