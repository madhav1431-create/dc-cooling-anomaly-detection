"""Causality, restart, calibration and recorded comparison checks."""
import json
import unittest

import numpy as np

from dataset import HERE
from diagnosis.recipe import starts
from early.trend import accumulate,calibrate,extend,FOLDER


class TestTrend(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(reference=.95,span=24,limit=.600000001,floor=.75)
        self.x=np.array([.72,.72,.72,.42,.35,.41,.40])
        self.reset=np.arange(len(self.x))==0

    def test_prefixes_and_bounds(self):
        adjusted=extend(self.x,.50,self.reset,self.cfg)
        self.assertTrue(.50<adjusted[3]<.80)
        self.assertEqual(adjusted[4],self.x[4])
        high=self.x>.50
        np.testing.assert_array_equal(adjusted[high],self.x[high])
        for n in range(1,len(self.x)+1):
            np.testing.assert_array_equal(adjusted[:n],extend(self.x[:n],.5,self.reset[:n],self.cfg))
        limit=calibrate(self.x,.5,self.reset,.95,24)
        np.testing.assert_array_equal(self.x,extend(self.x,.5,self.reset,dict(self.cfg,limit=limit)))

    def test_gap_run_row_segment_and_expiry(self):
        n=len(self.x)
        d=dict(time_s=np.arange(24*n).reshape(n,24)*10,row=np.arange(n)*24,
               segment=np.zeros(n),run=np.zeros(n))
        for key in d:
            broken={k:v.copy() for k,v in d.items()}
            broken[key][3:]+=40
            np.testing.assert_array_equal(extend(self.x,.50,starts(broken),self.cfg),self.x)
        self.assertEqual(extend(self.x,.50,self.reset,dict(self.cfg,span=2))[3],self.x[3])
        for x in (np.nan,np.inf,-.01,1.3):
            with self.assertRaises(ValueError):
                accumulate([x],.5,[True],.95,24)

    def test_comparison(self):
        report=json.loads((HERE/"reports/early.json").read_bytes())
        data=json.loads((HERE/"dashboard/viewer/dist/runs.json").read_bytes())
        self.assertEqual(data["trend"]["controls"],report["controls"])
        for run in data["runs"]:
            row=report["runs"][run["id"]]
            self.assertEqual(row["guarded_added"],data["trend"]["runs"][run["id"]]["guarded_added"])
            self.assertTrue(set(row["guarded_added"]).issubset(row["added"]))
            self.assertEqual(row["base"]["first"],row["guarded"]["first"])
            self.assertEqual(row["guarded"]["primary"]-row["base"]["primary"],len(row["guarded_added"]))
            self.assertEqual(row["base"]["wrong"],row["guarded"]["wrong"])
            if row["healthy"]:
                self.assertFalse(row["guarded_added"])
        self.assertEqual(report["controls"],dict(n=2537,base=254,trend=316,guarded=264))

    @unittest.skipUnless((FOLDER/"locked.json").exists(),"Requires local study models")
    def test_csv_without_labels_and_thermal_restart(self):
        from early.guard import GuardedTrend,agreement
        from ingest.predict import classify,read_csv
        from ingest.test_predict import text
        from targeted.channels import load
        from targeted.confirm import Followup
        ext=GuardedTrend()
        detector=Followup()
        for part,run,counts in [("test","rl10",(93,91,18)),("extra","cf6",(51,41,13))]:
            raw=load(part)
            ix=np.flatnonzero(raw["run"]==run)
            f=text(([t,20,*x] for i in ix for t,x in zip(raw["time_s"][i],raw["x"][i])))
            d,_=read_csv(f)
            pred=lambda sample:np.tile([1,0,0,0,0,0,0],(len(sample["x"]),1))
            records=classify(d,pred,trend=True)
            self.assertEqual(tuple(sum(r[k] for r in records) for k in
                                   ("warning","confirmed","extra_warning")),counts)
            a=np.array([r["original_score"] for r in records])
            s=np.array([r["anomaly_score"] for r in records])
            ref=detector.estimators[0]["ref"]
            np.testing.assert_array_equal(ext.extend(dict(d,y=np.ones(len(a))),a,detector.threshold,ref),s)
            end=40
            sub={k:v[:end] for k,v in d.items()}
            np.testing.assert_array_equal(ext.extend(sub,a[:end],detector.threshold,ref),s[:end])
            d["segment"][end:]+=1
            np.testing.assert_array_equal(agreement(ref,d)[end:],agreement(ref,{k:v[end:] for k,v in d.items()}))
            self.assertEqual(ext.extend(d,a,detector.threshold,ref)[end],a[end])


if __name__=="__main__":
    unittest.main()
