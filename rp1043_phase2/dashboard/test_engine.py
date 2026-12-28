"""Dashboard checks using small synthetic windows and, when present, the exported replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from alarms.notifications import GapPolicy
from dashboard.engine import CHANNELS, _replay, write_output


class ReplayTests(unittest.TestCase):
    def replay(self, scores, gap=0, low_flow=False):
        n = len(scores)
        x = np.ones((n, 24, 23), dtype="<f4")
        x[:, :, :4] = [54., 48., 74., 80.]
        x[:, :, 18:22] = x[:, :, :4]
        x[0, 0, 18] = -99.
        x[:, :, 7:9] = [210. if low_flow else 250., 200.]
        t = 10.*np.arange(n*24).reshape(n, 24)
        t[3:] += gap
        d = dict(x=x, time_s=t, row=24*np.arange(n)+2, segment=np.zeros(n),
                 run=["normal"]*n, family=["normal"]*n, level_code=[0]*n)
        policy = GapPolicy(.5, .75, [250., 200.])
        runs = _replay("test", d, scores, policy, {"normal":{"date":"1999-09-12"}})
        return runs[0]["windows"]

    def test_gap_waits_without_erasing_warnings(self):
        windows = self.replay([.6, .6, .6, .6, .6, .6, .5], gap=40.)
        self.assertEqual([v["index"] for v in windows], list(range(1,8)))
        self.assertEqual([v["warning"] for v in windows], [True]*6+[False])
        self.assertEqual([v["confirmed"] for v in windows], [False,False,True]*2+[False])
        self.assertEqual([v["count"] for v in windows], [1,2,3]*2+[0])
        self.assertEqual([v["index"] for v in windows if v["restart"]], [1,4])
        self.assertEqual(windows[3]["start"]-windows[2]["end"], 50.)

    def test_stable_and_bypass_alarms(self):
        self.assertTrue(self.replay([.1,.6])[1]["confirmed"])
        for example in (self.replay([.8]), self.replay([.6], low_flow=True)):
            self.assertTrue(example[0]["confirmed"] and example[0]["bypass"])

    def test_preserves_sensor_means_and_quality_flags(self):
        sample = self.replay([.4])[0]
        self.assertEqual(sample["load"], 50.)
        self.assertEqual(sample["questionable"], ["TWEI"])
        self.assertEqual(len(sample["readings"]), len(CHANNELS))
        self.assertEqual(sample["readings"][0], 54.)
        self.assertEqual(sample["readings"][18], round((54.*23-99.)/24.,4))

    def test_invalid_export_keeps_previous_replay(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"runs.json"
            write_output(p, {"one":"°F"})
            with self.assertRaises(ValueError):
                write_output(p, {"invalid":float("nan")})
            self.assertEqual(json.loads(p.read_bytes()), {"one":"°F"})
            self.assertEqual(list(Path(folder).iterdir()), [p])


class RecordedComparison(unittest.TestCase):
    def test_export_matches_held_out_replays(self):
        root = Path(__file__).resolve().parent
        snapshot = root/"viewer/dist/runs.json"
        previous = root.parent/"experiments/rp1043-alarms/rotation"
        if not (snapshot.exists() and previous.exists()):
            self.skipTest("Replay and prior research outputs required for the integration check")
        data = json.loads(snapshot.read_bytes())
        self.assertEqual([s["code"] for s in data["sensors"]], [c[0] for c in CHANNELS])
        self.assertEqual(len({r["id"] for r in data["runs"]}), 19)
        for part, n in (("test",1689), ("stress",425), ("extra",208), ("validation",1690)):
            rows = [w for run in data["runs"] if run["split"] == part for w in run["windows"]]
            self.assertEqual(len(rows),n)
            for w in rows:
                self.assertEqual(w["warning"], w["score"] > data["threshold"])
                self.assertFalse(w["confirmed"] and not w["warning"])
                self.assertEqual(len(w["readings"]), 23)
            if part != "validation":
                with np.load(previous/(part+".npz"), allow_pickle=False) as a:
                    for key, ref in (("warning","original"),("confirmed","gap"),("restart","start")):
                        np.testing.assert_array_equal([w[key] for w in rows], a[ref])


if __name__ == "__main__":
    unittest.main()
