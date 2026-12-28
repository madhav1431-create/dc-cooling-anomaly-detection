import json
import unittest
import numpy as np

from diagnosis.combined import combine
from diagnosis.recipe import status
from diagnosis.specialist import DEST, Specialist
from dataset import HERE
from targeted.channels import load

VIEW = HERE/"dashboard/viewer/dist/runs.json"


class Combination(unittest.TestCase):
    def test_only_uncertain_target_names_can_change(self):
        def row(c, strength=.8):
            p=np.zeros(7)
            p[c],p[0]=strength,1-strength
            return p
        base=np.stack([row(4),row(3,.2),row(5,.21),row(4,.2),row(3,.2)])
        a=np.stack([row(3),row(3),row(5,.51),row(4),row(3)])
        b=a.copy()
        b[-1]=row(5)
        c=np.stack([row(1)]*len(base))
        p,used=combine(base,dict(xgb=a,lstm=b,thermal=c))
        self.assertEqual(used,[[],["xgb","lstm"],[],[],[]])
        self.assertEqual(status(p[1],False,False),"clear")
        self.assertEqual(status(p[1],True,False),"pending")
        np.testing.assert_array_equal(p[[0,2,3,4]],base[[0,2,3,4]])

    @unittest.skipUnless(VIEW.exists(),"Requires replay")
    def test_recompute_display_and_all_counts(self):
        data=json.loads(VIEW.read_bytes())
        info=data["diagnosis"]
        self.assertEqual(info["default"],"combined")
        for part in info["shown"]:
            runs=[r for r in data["runs"] if r["split"]==part]
            for key in ("thermal","combined"):
                matrix=np.zeros((7,7),int)
                n=wrong=correct=confirmed=0
                for r in runs:
                    y=info["classes"].index(r["family"])
                    for w in r["windows"]:
                        v=w["alternatives"][key]
                        top=v["top"]
                        self.assertEqual(top,np.argmax(v["scores"]))
                        matrix[y,top]+=1
                        decision=status(np.array(v["scores"]),w["warning"],w["confirmed"])
                        self.assertEqual(decision,v["status"])
                        if key=="combined":
                            if w["voters"]:
                                self.assertIn(top,[3,5])
                                self.assertGreaterEqual(len(set(w["voters"])),2)
                                for k in w["voters"]:
                                    self.assertEqual(top,w["alternatives"][k]["top"])
                                q=np.mean([w["alternatives"][k]["scores"] for k in w["voters"]],axis=0)
                                np.testing.assert_allclose(q,v["scores"],atol=2e-8)
                                self.assertNotEqual(w["diagnosis"]["status"],"identified")
                            else:
                                self.assertEqual(w["diagnosis"],v)
                        n+=decision=="identified"
                        confirmed+=int(w["confirmed"])
                        if decision=="identified":
                            correct+=top==y
                            wrong+=top!=y
                np.testing.assert_array_equal(matrix,info["metrics"][part][key]["confusion"])
                counts=info["shown"][part][key]
                self.assertEqual([counts[k] for k in ("identified","correct","wrong","uncertain")],
                                 [n,correct,wrong,confirmed-n])

    @unittest.skipUnless((DEST/"locked.json").exists(),"Requires trained models")
    def test_prefix_without_labels_and_reset(self):
        bank=Specialist()
        d=load("train")
        keys=("x","time_s","run","segment","row")
        def batch(i,j):
            return {k:d[k][i:j].copy() for k in keys}
        full=batch(0,50)
        full["segment"][25:]+=10
        p=bank.predict(full)
        np.testing.assert_allclose(bank.predict(batch(0,25)),p[:25],atol=2e-6)
        np.testing.assert_allclose(bank.predict(batch(25,50)),p[25:],atol=2e-6)

    @unittest.skipUnless((DEST/"locked.json").exists(),"Requires trained models")
    def test_csv_inference_matches_dashboard(self):
        import csv
        from io import StringIO
        from ingest.predict import read_csv, HEADER, classify
        from diagnosis.combined import Combined
        tr=load("test")
        predictor=Combined()
        runs=json.loads(VIEW.read_bytes())["runs"]
        for name in ["cf12","rl10"]:
            replay=next(r["windows"] for r in runs if r["id"]==name)
            s=StringIO()
            writer=csv.writer(s)
            writer.writerow(HEADER)
            for i in np.flatnonzero(tr["run"]==name):
                writer.writerows([t,20,*x] for t,x in zip(tr["time_s"][i],tr["x"][i]))
            s.seek(0)
            batch,_=read_csv(s)
            output=classify(batch,predictor.predict,"Combined")
            self.assertEqual(len(output),len(replay))
            for row,w in zip(output,replay,strict=True):
                self.assertEqual(row["confirmed"],w["confirmed"])
                self.assertEqual(row["diagnosis_status"],w["alternatives"]["combined"]["status"])
                self.assertAlmostEqual(row["anomaly_score"],w["score"],places=9)
                for j,c in enumerate(["normal","fwc","fwe","rl","ro","cf","nc"]):
                    self.assertAlmostEqual(row["score_"+c],w["alternatives"]["combined"]["scores"][j],places=5)
