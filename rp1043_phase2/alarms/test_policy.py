"""Small deterministic checks. No model, internet or dataset required."""
from datetime import datetime, timedelta
import unittest

import numpy as np

from alarms.ibal import summarize
from alarms.policy import Confirmation


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.p = Confirmation(.5, .65, [250., 200.])
        self.x = np.ones((24, 23))
        self.x[:, :3] = [52, 45, 75]
        self.x[:, 7:9] = [250, 200]
        self.t = 10. * np.arange(24)

    def signal(self, i, score=.6, changing=False, run="A", seg=0, delay=0, jump=0):
        x = self.x.copy()
        if changing:
            x[12:, 2] += 5
        return self.p.update(score, x, self.t+240*i+delay, run, 24*i+jump, seg)

    def test_change_holds_three_then_clears(self):
        results = [self.signal(0, changing=True), self.signal(1, .7), self.signal(2),
                   self.signal(3, .5), self.signal(4, .65)]
        self.assertEqual([d.warning for d in results], [True, True, True, False, True])
        self.assertEqual([d.transition_confirmed for d in results], [False, False, True, False, True])
        self.assertEqual([d.range_confirmed for d in results], [False, False, True, False, False])
        self.assertFalse(self.signal(5, .65).range_confirmed)
        self.assertTrue(self.signal(6, .66).range_confirmed)

    def test_change_from_previous_block(self):
        self.signal(0, .1)
        self.x[:, 2] += 1
        self.assertTrue(self.signal(1).changing)
        self.assertFalse(self.signal(2).transition_confirmed)
        self.assertTrue(self.signal(3).transition_confirmed)

    def test_no_leak_across_interruptions(self):
        for kwargs in (dict(run="B"), dict(seg=1), dict(delay=6), dict(delay=-6), dict(jump=1)):
            self.p.reset()
            self.signal(0, .8)
            after = self.signal(1, .6, True, **kwargs)
            self.assertEqual(after.count, 1)
            self.assertFalse(after.transition_confirmed or after.range_confirmed)

    def test_invalid_window_resets(self):
        for v in (float("nan"), 1.1, -.01):
            self.signal(0, .9)
            with self.assertRaises(ValueError):
                self.signal(1, v)
            self.assertIsNone(self.p.previous)
        with self.assertRaises(ValueError):
            self.p.update(.7, self.x, self.t * 2, "A", 0, 0)
        with self.assertRaises(ValueError):
            self.p.update(.7, self.x[:, :-1], self.t, "A", 0, 0)

    def test_strong_and_low_flow_bypass(self):
        self.assertTrue(self.signal(0, .8, True).range_confirmed)
        self.assertTrue(self.signal(1, .55, True).range_confirmed)
        self.p.reset()
        self.x[:, 7] = 230
        d = self.signal(0, .61, True)
        self.assertTrue(d.bypass and d.transition_confirmed and d.range_confirmed)

    def test_ibal_gap_and_shutdown(self):
        t = datetime(2020, 1, 1)
        rows = [(t+timedelta(seconds=10*i), i!=24, 2400., 40. if i<24 else 45.)
                for i in range(75) if i != 49]
        r = summarize(rows)
        self.assertEqual((r["windows"], r["gaps"], r["first_windows"], r["tagged"]), (3, 1, 3, 0))
        self.assertEqual(r["unused_tail_samples"], 1)


if __name__ == "__main__":
    unittest.main()
