"""Window boundary, causal feature and deployment regression checks."""
import json
import unittest
from pathlib import Path

import numpy as np
from diagnosis.recipe import CLASSES, HISTORY, MODELS, OUT, history, starts, status
from targeted.channels import load

ROOT = Path(__file__).resolve().parents[1]


class Rules(unittest.TestCase):
    def test_masks(self):
        clear = np.array([.03,.62,.26,.03,.02,.02,.02])
        self.assertEqual(status(clear,False,False),"clear")
        self.assertEqual(status(clear,True,False),"pending")
        self.assertEqual(status(clear,True,True),"identified")
        for p in ([.71,.25,.04,0,0,0,0],[0,.54,.2,.26,0,0,0],[0,.56,.44,0,0,0,0]):
            self.assertEqual(status(np.array(p),True,True),"uncertain")

    def test_clock_and_history(self):
        t=np.arange(24*6).reshape(6,24)*10
        t[2:]+=50
        d=dict(row=24*np.arange(6),time_s=t,run=np.array(list("aaaabb")),segment=np.array([1,1,1,2,2,2]))
        reset=starts(d)
        np.testing.assert_array_equal(reset,[True,False,True,True,True,False])
        seq=history(np.arange(6)[:,None],reset)
        self.assertEqual(seq.shape,(6,HISTORY,1))
        np.testing.assert_array_equal(seq[:,-1,0],np.arange(6))
        np.testing.assert_array_equal(seq[:,-2,0],[-99,0,-99,-99,-99,4])

    @unittest.skipUnless((OUT/"results.json").exists(),"Requires trained artifacts")
    def test_feature_causality(self):
        import joblib
        from prepare import digest
        lock=json.loads((OUT/"locked.json").read_bytes())
        path=OUT/"reference.joblib"
        self.assertEqual(digest(path.read_bytes()),lock["files"][path.name])
        prep=joblib.load(path)
        original=load("test")
        d={k:original[k][:40] for k in ("run","segment","time_s","row","x")}
        a,reset=prep.transform(d)
        short={k:v[:23] for k,v in d.items()}
        short["run"]=np.full(23,"blind")
        short["time_s"]=short["time_s"]+50000.
        b,reset_b=prep.transform(short)
        np.testing.assert_allclose(a[:23],b,atol=1e-5)
        np.testing.assert_array_equal(reset[:23],reset_b)

    @unittest.skipUnless((OUT/"results.json").exists(),"Requires trained artifacts")
    def test_viewer_scores_and_gates_for_every_model(self):
        data=json.loads((ROOT/"dashboard/viewer/dist/runs.json").read_bytes())
        info=data["diagnosis"]
        self.assertEqual(info["classes"],CLASSES)
        for part in ("test","stress","validation","extra"):
            windows=[w for r in data["runs"] if r["split"]==part for w in r["windows"]]
            with np.load(OUT/(part+".npz"),allow_pickle=False) as f:
                for key in MODELS:
                    rows=[w["diagnosis"] if key==info["selected"] else w["alternatives"][key]
                          for w in windows]
                    p=f[key]
                    np.testing.assert_allclose([r["scores"] for r in rows],p,atol=1e-7)
                    np.testing.assert_array_equal([r["top"] for r in rows],p.argmax(1))
                    states=[status(v,w["warning"],w["confirmed"]) for v,w in zip(p,windows,strict=True)]
                    self.assertEqual([r["status"] for r in rows],states)
                    called=np.array(states)=="identified"
                    counts=info["shown"][part][key]
                    self.assertEqual(counts["identified"],int(called.sum()))
                    self.assertEqual(counts["correct"],int((called & (p.argmax(1)==f["y"])).sum()))
                    self.assertEqual(counts["confirmed"],counts["identified"]+counts["uncertain"])


if __name__=="__main__":
    unittest.main()
