"""Regression checks for conservative thermal consistency filtering."""
import json
import unittest

import numpy as np

from dataset import HERE
from early.consistency import screen
from early.trend import FOLDER
from prepare import digest


class ConsistencyTests(unittest.TestCase):
    def mask(self,scores,pattern,reset=(),added=()):
        scores=np.asarray(scores)
        begin=np.arange(len(scores))==0
        begin[list(reset)]=True
        extra=np.zeros(len(scores),bool)
        extra[list(added)]=True
        warn=scores>.5
        return screen(scores,begin,warn&(scores<.8),{"heat_imbalance":np.array(pattern,bool)},warn,extra)!=""

    def test_breaks_and_release(self):
        # Two readings must agree, then four more windows at most unless the evidence renews.
        self.assertEqual(self.mask([.6]*7,[1,1,0,0,0,0,0]).tolist(),[False]+[True]*5+[False])
        self.assertFalse(self.mask([.6,.6],[1,1],reset=[1]).any())
        self.assertFalse(self.mask([.6,.8],[1,1]).any())
        self.assertEqual(self.mask([.6,.6,.74,.5],[1,1,1,0]).tolist(),[False,True,False,False])
        self.assertEqual(self.mask([.6]*12,[1]*12).sum(),6)
        self.assertFalse(self.mask([.6]*6,[0,0,0,1,1,1]).any())

    def test_consistency_report(self):
        audit=json.loads((HERE/"reports/consistency.json").read_bytes())
        self.assertEqual(audit["source"],digest((HERE/"early/consistency.py").read_bytes()))
        for name,study in audit["studies"].items():
            for r in study["rows"]:
                if not r["healthy"]:
                    self.assertEqual((r["lost"],r["changed_confirmations"]),(0,0))
                self.assertEqual(r["previous"]-r["checked"],len(r["filtered"]))
            self.assertLessEqual(study["controls"]["checked"],study["controls"]["previous"])
        replay={r["run"]:r for r in audit["studies"]["fixed"]["rows"]}
        for k,primary,confirmed,named in [("rl10",93,91,69),("cf6",51,41,6),("cf12",174,160,116)]:
            r=replay[k]
            self.assertEqual(r["before"],r["after"])
            self.assertEqual([r["after"][key] for key in ("primary","confirmed","correct")],
                             [primary,confirmed,named])
        self.assertEqual(replay["normal b"]["filtered"],[195,196,197,198])
        self.assertEqual(replay["normal b"]["after"]["confirmed"],0)

    @unittest.skipUnless((FOLDER/"locked.json").exists(),"Requires the local trained detector")
    def test_previous_default_and_filtered_csv(self):
        from ingest.predict import classify,read_csv,_detector
        from ingest.test_predict import text
        from targeted.channels import load
        from early.consistency import CheckedTrend
        d=load("stress")
        ix=np.flatnonzero(d["run"]=="normal b")
        f=text(([t,20,*x] for i in ix for t,x in zip(d["time_s"][i],d["x"][i])))
        inputs,_=read_csv(f)
        predict=lambda d:np.tile([0,0,0,1,0,0,0],(len(d["x"]),1))
        raw=classify(inputs,predict)
        prev=classify(inputs,predict,trend=True,filter_trend=False)
        rows=classify(inputs,predict,trend=True)
        for records,count in ((raw,11),(prev,11),(rows,7)):
            self.assertEqual(sum(r["warning"] for r in records),count)
        self.assertFalse(any(r["confirmed"] or r["displayed_fault"] for r in rows))
        self.assertEqual([r["window"] for r in rows if r["filtered"]],[195,196,197,198])
        for a,b in zip(prev,rows,strict=True):
            self.assertEqual(a["warning"],b["unfiltered_warning"])
            self.assertEqual(a["anomaly_score"],b["anomaly_score"])
            self.assertEqual(b["warning"],b["unfiltered_warning"] and not b["filtered"])
        model,_=_detector()
        check=CheckedTrend()
        short={k:v[:196] for k,v in inputs.items()}
        short["run"]=np.full(196,"cf6")
        short["y"]=np.ones(196)
        base=np.array([r["anomaly_score"] for r in raw[:196]])
        _,keep,why=check.assess(short,base,model.threshold,model.estimators[0])
        np.testing.assert_array_equal(keep,[r["warning"] for r in rows[:196]])
        np.testing.assert_array_equal(why,[r["filter_reason"] for r in rows[:196]])


if __name__=="__main__":
    unittest.main()
