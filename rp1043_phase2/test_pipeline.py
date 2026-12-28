"""Offline regression tests. No detector is fitted, and no scores use real data."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from dataset import CFG, DATA, INPUTS, HEALTHY_ONLY, checked, load_split, scaling, transform
from evaluation import cutoff, summarize
from experiment import main, preview
from models import DETECTORS, features_for, anomaly_scores
from prepare import data_mask, validate_plan, window_index


class BoundaryTests(unittest.TestCase):
    def test_duplicate_run_rejected(self):
        cfg = deepcopy(CFG)
        cfg["splits"]["train"].append("normal")
        with self.assertRaises(ValueError):
            validate_plan(cfg)

    def test_leaky_feature_rejected(self):
        cfg = deepcopy(CFG)
        cfg["features"].append("Active Fault")
        with self.assertRaises(ValueError):
            validate_plan(cfg)

    def test_clock_breaks(self):
        for dt in (0, -5, 4.99, 15.01, 150):
            t = np.arange(72, dtype=float) * 10
            t[25:] += dt - 10
            ix, seg = window_index(t, np.ones(72, dtype=bool), CFG)
            self.assertEqual(ix[:, 0].tolist(), [0, 25])
            self.assertEqual(seg.tolist(), [0, 1])

    def test_boundaries_inclusive(self):
        for dt in (5, 15):
            ix, _ = window_index(np.arange(49) * dt, np.ones(49, dtype=bool), CFG)
            self.assertEqual(ix.tolist(), [list(range(24)), list(range(24, 48))])

    def test_invalid_and_missing_values(self):
        a = np.ones((49, 11))
        a[:, 0], a[:, 1] = np.arange(49) * 10, 20
        for field, bad in ((0, np.nan), (1, 17), (2, np.inf), (8, 0.9), (8, 201), (10, np.nan)):
            b = a.copy()
            b[24, field] = bad
            valid = data_mask(b, CFG)
            self.assertEqual(int(valid.sum()), 48)
            ix, seg = window_index(b[:, 0], valid, CFG)
            self.assertEqual(ix[:, 0].tolist(), [0, 25])
            self.assertNotEqual(seg[0], seg[1])

    def test_partial_windows_dropped(self):
        ix, _ = window_index(np.arange(23) * 10, np.ones(23, dtype=bool), CFG)
        self.assertEqual(ix.shape, (0, 24))


class AlarmTests(unittest.TestCase):
    def test_budget_and_ties(self):
        scores = np.arange(422, dtype=float)
        self.assertEqual(cutoff(scores), 417)
        self.assertEqual(int((scores > cutoff(scores)).sum()), 4)
        scores[-8:] = 430
        self.assertEqual(int((scores > cutoff(scores)).sum()), 0)
        self.assertEqual(cutoff([1, 0, 3]), 3)

    def test_bad_scores_rejected(self):
        for obj in ([], [np.nan], [1, np.inf], [[1, 2]]):
            with self.assertRaises(ValueError):
                cutoff(obj)

    def test_bursts_and_unequal_family_sizes(self):
        d = {"y": np.array([0]*6 + [1]*4), "family": np.array(["normal"]*6 + ["cf"]*3 + ["nc"]),
             "run": np.array(["a"]*4 + ["b"]*2 + ["cf12"]*3 + ["nc1"]),
             "segment": np.array([1, 1, 2, 2, 2, 2, 0, 0, 0, 0]),
             "row": np.array([2, 26, 50, 98, 122, 146, 2, 26, 50, 2]),
             "time_s": np.tile(np.arange(24) * 10, (10, 1))}
        s = np.array([1, 1, 1, 1, 1, 0, 1, 1, 1, 0])
        r = summarize(d, s, 0.5)
        self.assertEqual((r["false_alarm_bursts"], r["false_alarms"]), (4, 5))
        self.assertAlmostEqual(r["bursts_per_healthy_hour"], 10)
        self.assertEqual((r["recall"], r["macro_recall"]), (0.75, 0.5))
        self.assertEqual((r["precision"], r["f1"]), (3 / 8, 0.5))
        self.assertIsNone(summarize(d, s, 1)["precision"])

    def test_fault_only_challenge(self):
        r = summarize({"y": np.ones(2), "family": np.array(["cf"]*2),
                       "run": np.array(["cf6"]*2)}, [0.1, 0.2], 0.1)
        self.assertEqual(r["recall"], 0.5)
        for k in ("precision", "false_positive_rate", "bursts_per_healthy_hour", "f1"):
            self.assertNotIn(k, r)

    def test_score_orientation(self):
        x = np.ones((3, 24, 7))
        class Fake:
            classes_ = np.array([1, 0])

            def predict_proba(self, a):
                return np.tile([0.8, 0.2], (len(a), 1))

            def predict(self, a, verbose=0):
                return a * 3

            def score_samples(self, a):
                return np.full(len(a), -0.6)

        for name, expected in (("lstm_ae", 4), ("rf", 0.8), ("iforest", 0.6)):
            np.testing.assert_allclose(anomaly_scores(name, Fake(), x), expected)
        with self.assertRaises(ValueError):
            features_for("rf", x[:, :-1])


@unittest.skipUnless((DATA / "audit.json").exists(), "Build the dataset to run integration tests")
class PreparedTests(unittest.TestCase):
    def test_integrity_and_separation(self):
        seen = set()
        for split in CFG["splits"]:
            part = load_split(split)
            runs = set(part["run"])
            self.assertTrue(runs.isdisjoint(seen))
            seen.update(runs)
        self.assertEqual(len(seen), 36)
        manifest = json.loads((DATA / "runs.json").read_bytes())
        self.assertEqual(len(manifest), 59)
        self.assertEqual(len({manifest[r]["sensor_sha256"] for r in seen}), 36)
        self.assertTrue(all(manifest[r]["reason"] for r in set(manifest) - seen))

    def test_tamper_guard(self):
        with self.assertRaises(ValueError):
            checked(DATA, "train.npz", {"file_hashes": {"train.npz": "wrong"}})

    def test_healthy_only_scale(self):
        train = load_split("train")
        scale = scaling(train, "flows")
        train["x"][train["y"] == 1] = 1e6
        np.testing.assert_array_equal(scaling(train, "flows"), scale)
        x = transform(train, scale)[train["y"] == 0].astype(np.float64)
        np.testing.assert_allclose(x.mean(axis=(0, 1)), 0, atol=1e-6)
        np.testing.assert_allclose(x.std(axis=(0, 1)), 1, atol=1e-6)
        with self.assertRaises(ValueError):
            scaling(load_split("validation"), "core")

    def test_eight_primary_configurations(self):
        for name in DETECTORS:
            for sensors, nf in INPUTS.items():
                info, _, _, _, _, v = preview(name, sensors)
                n, nv = (1692, 422) if name in HEALTHY_ONLY else (4008, 1690)
                shape = [n, 2 * nf] if name in ("rf", "iforest") else [n, 24, nf]
                self.assertEqual(info["train_shape"], shape)
                self.assertEqual(len(v["y"]), nv)
                self.assertEqual(info["calibration_windows"], 422)
                self.assertTrue(set(info["train_runs"]) <= set(CFG["splits"]["train"]))
                self.assertTrue(set(info["validation_runs"]) <= set(CFG["splits"]["validation"]))

    def test_old_pump_sensitivity(self):
        info = preview("rf", "core", drop_pump=True)[0]
        self.assertEqual(info["train_counts"], [1692, 2106])
        self.assertEqual(info["validation_counts"], [422, 1056])
        self.assertNotIn("fwc40", info["train_runs"])
        self.assertNotIn("fwc30", info["validation_runs"])

    def test_default_is_preview(self):
        with patch("experiment.fit_one") as fit, patch("dataset.load_split", wraps=load_split) as loader:
            with redirect_stdout(io.StringIO()) as out:
                main([])
            self.assertEqual(json.loads(out.getvalue())["mode"], "preview")
            self.assertEqual([c.args[0] for c in loader.call_args_list], ["train", "validation"])
            fit.assert_not_called()

    def test_holdout_requires_explicit_training_flag(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--score-holdout"])


if __name__ == "__main__":
    unittest.main()
