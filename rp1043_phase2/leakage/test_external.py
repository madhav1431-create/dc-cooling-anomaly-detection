"""Guard tests only. Synthetic inputs here are not experimental validation."""
import unittest
import numpy as np

from leakage.external_chiller import prepare, fingerprints, FIELDS


class ExternalDataTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(96*len(FIELDS), dtype=float).reshape(96, -1) / 100
        x[:, 6] = 50
        self.raw = dict(x=x, time_s=np.tile(np.arange(48) * 10., 2), status=np.full(96, 20),
                        undercharge_pct=np.repeat([0, 10], 48), run=np.repeat(["A", "B"], 48),
                        units=np.array("RP-1043"), columns=np.array(FIELDS))

    def test_runs_and_clock(self):
        a = prepare(self.raw, set())
        np.testing.assert_array_equal(a["y"], [0, 0, 1, 1])
        self.raw["time_s"][24:48] += 100.
        b = prepare(self.raw, set())
        self.assertNotEqual(b["segment"][0], b["segment"][1])

    def test_known_measurement(self):
        with self.assertRaises(ValueError):
            prepare(self.raw, fingerprints(self.raw["x"][12:13]))

    def test_duplicate_across_runs(self):
        self.raw["x"][48] = self.raw["x"][1]
        with self.assertRaises(ValueError):
            prepare(self.raw, set())

    def test_columns(self):
        self.raw["columns"] = self.raw["columns"][::-1]
        with self.assertRaises(ValueError):
            prepare(self.raw, set())

    def test_one_class_or_mixed_run(self):
        for pct in (np.zeros(96), np.tile([0, 10], 48)):
            with self.assertRaises(ValueError):
                prepare(dict(self.raw, undercharge_pct=pct), set())

    def test_short_experiment(self):
        self.raw["status"][:30] = 0
        with self.assertRaises(ValueError):
            prepare(self.raw, set())


if __name__ == "__main__":
    unittest.main()
