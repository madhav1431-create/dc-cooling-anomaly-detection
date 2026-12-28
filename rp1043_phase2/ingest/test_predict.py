"""Schema, continuity, alarm gates and frozen replay equivalence."""
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from alarms.notifications import GapPolicy
from dataset import HERE
from diagnosis.recipe import OUT, status
from ingest.predict import HEADER, classify, export_csv, read_csv


def samples(n):
    return [[10*i, 20, 54, 48, 74, 80, 36, 86, 48, 250, 200] + [42]*14 for i in range(n)]


def text(rows, header=HEADER):
    stream = StringIO()
    w = csv.writer(stream)
    w.writerow(header)
    w.writerows(rows)
    stream.seek(0)
    return stream


class Recording(unittest.TestCase):
    def test_reordered_columns_and_single_window(self):
        d, counts = read_csv(text([r[::-1] for r in samples(25)], HEADER[::-1]))
        self.assertEqual(counts["unused_tail"], 1)
        self.assertEqual(set(d), {"x","row","segment","run","time_s"})
        self.assertEqual(d["x"].shape, (1,24,23))
        np.testing.assert_array_equal(d["x"][0,0,:9], samples(1)[0][2:11])

    def test_wrong_units_duplicates_missing_values_and_short_input(self):
        for bad in (text(samples(24), [c.replace("degF","degC") for c in HEADER]),
                    text(samples(24), HEADER[:-1]+[HEADER[0]]), text(samples(23)),
                    text(samples(24), HEADER+["class"]), text(samples(24)+[[]]),
                    text(samples(24)+[[0,20]+["nan"]*23]),
                    text(samples(24)+[[0,20]+["=1+1"]*23])):
            with self.assertRaises(ValueError):
                read_csv(bad)

    def test_never_bridge_idle_periods_or_breaks(self):
        rows = samples(100)
        rows[24][1] = 0
        rows[49][8] = 201
        for row in rows[74:]:
            row[0] += 20
        d, counts = read_csv(text(rows))
        self.assertEqual(counts, dict(rows=100,excluded=2,unused_tail=2,windows=4,usable_segments=4))
        np.testing.assert_array_equal(d["row"], [2,27,52,76])
        np.testing.assert_array_equal(d["segment"][1:] > d["segment"][:-1], [True]*3)
        np.testing.assert_array_equal(np.diff(d["time_s"]), np.full((4,23),10))

    def test_injected_scores_only_display_after_confirmation(self):
        rows = samples(144)
        for row in rows[72:]:
            row[0] -= 720
        d, _ = read_csv(text(rows))
        detector = SimpleNamespace(threshold=.5, scores=lambda batch: np.full(6,.6))
        policy = GapPolicy(.5, .75, [250,200])
        p = np.tile([0,0,0,.9,0,.1,0], (6,1))
        p[-1] = [.6,0,0,.3,0,.1,0]
        with patch("ingest.predict._detector", return_value=(detector,policy)):
            results = classify(d, lambda batch: p, "Example")
            with self.assertRaises(ValueError):
                classify(d, lambda batch: p[:-1], "Incomplete")
        self.assertEqual([r["restart"] for r in results], [True,False,False]*2)
        self.assertEqual([r["diagnosis_status"] for r in results],
                         ["pending","pending","identified","pending","pending","uncertain"])
        self.assertEqual([r["displayed_fault"] for r in results],
                         ["","","Refrigerant undercharge","","",""])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.csv"
            export_csv(path, results)
            with self.assertRaises(FileExistsError):
                export_csv(path, results)
            with path.open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6)

    @unittest.skipUnless((OUT/"test.npz").exists(), "Requires the trusted local study")
    def test_recorded_csv_matches_frozen_predictions(self):
        from targeted.channels import load
        data = load("test")
        ix = np.flatnonzero(data["run"] == "cf12")
        recording = text(([t,20,*x] for i in ix for t,x in zip(data["time_s"][i],data["x"][i])))
        d, counts = read_csv(recording)
        self.assertEqual(counts["windows"], len(ix))
        rows = classify(d)
        path = HERE/"experiments/rp1043-charge-followup/final/test_scores.npz"
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_allclose([r["anomaly_score"] for r in rows], old["score"][ix],atol=1e-12)
        path = HERE/"experiments/rp1043-alarms/rotation/test.npz"
        with np.load(path, allow_pickle=False) as old, np.load(OUT/"test.npz", allow_pickle=False) as dx:
            np.testing.assert_array_equal([r["confirmed"] for r in rows], old["gap"][ix])
            expected = [status(dx["extra"][i],old["original"][i],old["gap"][i]) for i in ix]
            self.assertEqual([r["diagnosis_status"] for r in rows], expected)
            np.testing.assert_allclose([r["score_cf"] for r in rows],dx["extra"][ix,5],atol=1e-8)


if __name__ == "__main__":
    unittest.main()
