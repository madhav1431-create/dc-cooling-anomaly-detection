"""Check the distributable models and published tables without any raw study data."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import comparators, inference

HERE = Path(__file__).parent
DEMO = (HERE / "example_synthetic.csv").read_bytes()
RESULTS = HERE / "results"


class ReleaseTests(unittest.TestCase):
    def test_frozen_examples(self):
        r = inference.score_csv(DEMO)
        self.assertEqual(r.diagnosis.tolist(), ["normal", "fwc", "fwc", "fwc", "fwc", "fwe", "rl"])
        self.assertEqual(r.guarded.tolist(), [False, False, False, True, True, True, True])
        self.assertEqual(r.improved.tolist(), [False, False, True, False, True, True, True])
        self.assertTrue((r.loc[r.guarded != r.improved, "diagnosis"] == "fwc").all())

    def test_metadata_and_order(self):
        lines = DEMO.decode().splitlines()
        raw = "\n".join(
            ",".join([*reversed(line.split(",")), "Label" if i == 0 else "ignore"])
            for i, line in enumerate(lines)
        )
        pd.testing.assert_frame_equal(
            inference.score_csv(raw.encode("utf-8-sig")), inference.score_csv(DEMO)
        )
        one = inference.infer(inference.parse(DEMO))
        many = inference.infer(np.tile(inference.parse(DEMO), (75, 1)))
        for name, flags in one[3].items():
            np.testing.assert_array_equal(np.tile(flags, 75), many[3][name])

    def test_reject_bad_csv(self):
        header, row, *_ = DEMO.splitlines()
        for data in (
            b"",
            header,
            DEMO.replace(b"TEO", b"TEI"),
            DEMO.replace(b"TEO", b"Missing"),
            DEMO.replace(b"10,", b"NaN,"),
            DEMO.replace(b"10,", b"6,"),
            DEMO.replace(b"28,", b"inf,"),
            DEMO.replace(b"28,", b","),
            DEMO + b"10,9",
            DEMO + b"\xff",
            header + b"\n" + (row + b"\n") * 25001,
            b" " * (10 * 1024**2 + 1),
        ):
            with self.assertRaises(ValueError):
                inference.parse(data)

    def test_integrity_guard(self):
        with patch.object(inference, "HASHES", {"forest.npz": "bad"}):
            with self.assertRaisesRegex(ValueError, "digest"):
                inference.load()

    def test_comparators(self):
        raw = b"TEI,TEO,TCI,TCO,TRE,TRC,T_suc,TR_dis,Cond_Capacity,Evap_Capacity\n10,8,28,31,5,36,8,46,115,96\n"
        for name, expected, alert in zip(
            comparators.MODELS,
            ("nc", "normal", "normal", "nc", "normal", "normal"),
            (1, 0, 1, 1, 0, 0),
            strict=True,
        ):
            result = comparators.score_csv(raw, name).iloc[0]
            self.assertEqual(result.top_class, expected)
            self.assertEqual(result.warning, bool(alert))
        with self.assertRaises(ValueError):
            comparators.score_csv(DEMO, "pooled")
        with self.assertRaises(ValueError):
            comparators.score_csv(raw.replace(b"115", b"-5"), "pooled")

    def test_aggregates(self):
        pooled, conditions = [], []
        for name in ("followup", "fresh"):
            frames = [
                pd.read_csv(RESULTS / f"{name}_{suffix}.csv")
                for suffix in ("draws", "conditions", "comparison")
            ]
            draws, pairs, reported = frames
            key = ["design", "seed", "order", "method"]
            self.assertFalse(draws.duplicated(key).any())
            counts = pairs.groupby(key)[["healthy", "fp", "mild", "hit"]].sum().sort_index()
            actual = draws.set_index(key)[["healthy", "fp", "mild", "mild_alerts"]].sort_index()
            self.assertTrue(counts.index.equals(actual.index))
            np.testing.assert_array_equal(counts.values, actual.values)
            group = ["design", "method"]
            cols = ["recall", "fpr", "mild_correct", "correct"]
            pd.testing.assert_frame_equal(
                draws.groupby(group)[cols].mean().sort_index(),
                reported.set_index(group)[cols].sort_index(),
                atol=1e-12,
            )
            pooled.extend(draws.loc[draws.method == "robust", "fpr"])
            conditions.extend(pairs.loc[pairs.method == "robust", "fpr"])
        self.assertEqual((len(pooled), len(conditions)), (255, 1335))
        self.assertLess(max(pooled), 0.01)
        self.assertEqual(sum(v >= 0.01 for v in conditions), 8)
        self.assertEqual(max(conditions), 2 / 128)


if __name__ == "__main__":
    unittest.main()
