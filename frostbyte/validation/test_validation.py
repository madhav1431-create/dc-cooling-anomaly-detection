"""No raw sensor data needed for these checks."""

import unittest

import numpy as np

if __package__:
    from . import validate as v
else:
    import validate as v


def mock_infer(x):
    if not v.valid_rows(x).all():
        raise ValueError("Invalid sensor")
    return None, np.ones(len(x)), None, {k: np.ones(len(x), bool) for k in v.METHODS}


class ValidationTests(unittest.TestCase):
    def test_bad_rows_are_unknown(self):
        a = np.array([[10.0, 6.0, 28.0, 31.0, 5.0, 36.0, 8.0, 45.0]] * 3)
        self.assertEqual(v.check_rejection(mock_infer, list(range(8)), a), 19)
        a[0, 0] = np.nan
        a[1, 2] = np.inf
        _, label, alarms = v.classify(mock_infer, a)
        np.testing.assert_array_equal(label, [-1, -1, 1])
        np.testing.assert_array_equal(alarms["robust"], [-1, -1, 1])
        valid, label, alarms = v.classify(self.fail, a[:2])
        self.assertFalse(valid.any())
        self.assertTrue((label == -1).all())
        self.assertTrue((alarms["guarded"] == -1).all())
        with self.assertRaises(ValueError):
            v.valid_rows(a[:, :7])

    def test_missing_fault_counts_as_miss(self):
        y = np.array([0, 0, 1, 1, 1])
        level = np.array([0, 0, 1, 1, 1])
        valid = np.array([True, False, True, True, False])
        labels = np.array([1, -1, 1, 2, -1])
        alarm = np.array([1, -1, 1, 1, -1])
        r = v.stress_metrics(y, level, valid, labels, alarm)
        self.assertEqual(r["false_alarm"][0], 1.0)
        self.assertAlmostEqual(r["fault_recall"][0], 2 / 3)
        self.assertAlmostEqual(r["mild_correct"][0], 1 / 3)
        self.assertAlmostEqual(r["mild_valid_correct"][0], 0.5)

    def test_strict_boundary(self):
        y = np.arange(101) // 100
        a = np.zeros(101, int)
        a[0] = 1
        r = v.stress_metrics(y, y, np.ones(101, bool), y, a)
        self.assertAlmostEqual(r["false_alarm"][0], 0.01)
        self.assertFalse(r["below_goal"][0])

    def test_published_scenarios(self):
        r = v.table(v.HERE / "stress.csv")
        self.assertEqual(len(r), 52)
        by_key = {
            (row["scenario"], row["method"], row["sensor"], float(row["level"])): row for row in r
        }
        self.assertEqual(len(by_key), len(r))
        for method, fp, hits in (("guarded", 2, 14), ("robust", 0, 21)):
            clean = by_key["clean", method, "all", 0]
            self.assertAlmostEqual(float(clean["false_alarm"]), fp / 288)
            self.assertAlmostEqual(float(clean["mild_correct"]), hits / 73)
        for p in (0.01, 0.05):
            row = by_key["cell_dropout", "robust", "all", p]
            self.assertAlmostEqual(float(row["coverage"]), (1 - p) ** 8, delta=0.005)
            self.assertLessEqual(float(row["mild_correct"]), float(row["mild_valid_correct"]))

    def test_published_pairing(self):
        actual = v.paired(v.RESULTS)
        published = v.table(v.HERE / "paired.csv")
        self.assertEqual(len(actual), len(published))
        for row, expected in zip(actual, published, strict=True):
            for k in row:
                if k in ("metric", "omitted_pair"):
                    self.assertEqual(str(row[k]), expected[k])
                else:
                    self.assertAlmostEqual(float(row[k]), float(expected[k]), places=8)
            self.assertEqual(
                sum(int(row[k]) for k in ("higher_draws", "lower_draws", "equal_draws")), 60
            )


if __name__ == "__main__":
    unittest.main()
