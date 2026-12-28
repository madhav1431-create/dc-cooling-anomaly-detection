"""Read onboard water and power channels, preserving the original partition and every baseline window."""
import argparse
import json
from zipfile import ZipFile

import numpy as np

from dataset import HERE, DATA, CFG
from improvement.data import FIELDS as ORIGINAL, load as load_v2
from prepare import DEFAULT_ZIP, digest, numeric, write_json
from workbooks import xlrd

CACHE = HERE / "prepared_targeted"
ROOT = HERE / "experiments" / "rp1043-targeted-v3"
EXTRA = ["TWEI","TWEO","TWCI","TWCO","Amps"]
FIELDS = ORIGINAL + EXTRA
LOCK = ROOT / "locked.json"


def load(part):
    d = load_v2(part)
    f = CACHE / (part + ".npz")
    record = json.loads(f.with_suffix(".json").read_bytes())
    if record["columns"] != FIELDS or digest(f.read_bytes()) != record["sha256"]:
        raise ValueError("Channel cache changed")
    with np.load(f,allow_pickle=False) as a:
        for k in ("run","row","time_s"):
            np.testing.assert_array_equal(a[k], d[k])
        d["x"]=np.concatenate([d["x"],a["new"]],axis=-1)
    if not np.isfinite(d["x"]).all():
        raise ValueError("Incomplete windows")
    return d


def build(stage):
    if stage=="test" and not LOCK.exists():
        raise ValueError("Lock the study before test extraction")
    if digest(DEFAULT_ZIP.read_bytes()) != CFG["archive_sha256"]:
        raise ValueError("Wrong ZIP version")
    CACHE.mkdir(exist_ok=True)
    manifest=json.loads((DATA/"runs.json").read_bytes())
    parts=["train","validation"] if stage=="develop" else ["test","extra","stress"]
    with ZipFile(DEFAULT_ZIP) as z:
        for part in parts:
            f=CACHE/(part+".npz")
            if f.exists():
                load(part)
                continue
            d=load_v2(part)
            new=np.empty((*d["x"].shape[:2],len(EXTRA)),dtype="<f4")
            for run in np.unique(d["run"]):
                book=xlrd.open_workbook(file_contents=z.read(manifest[run]["path"]),on_demand=True)
                try:
                    raw=numeric(book.sheet_by_name("Complete Data Set"),["Time",*FIELDS])
                finally:
                    book.release_resources()
                idx=d["run"]==run
                rows=d["row"][idx,None]-2+np.arange(24)
                records=raw[rows]
                np.testing.assert_array_equal(records[:,:,0],d["time_s"][idx])
                np.testing.assert_array_equal(records[:,:,1:1+len(ORIGINAL)].astype("<f4"),d["x"][idx])
                new[idx]=records[:,:,-len(EXTRA):]
            if not np.isfinite(new).all():
                raise ValueError(f"Missing source entries in {part}")
            np.savez_compressed(f,new=new,run=d["run"],row=d["row"],time_s=d["time_s"])
            write_json(f.with_suffix(".json"),dict(columns=FIELDS,sha256=digest(f.read_bytes()),
                       windows=len(new),source=CFG["archive_sha256"]))
            print(part,len(new),"aligned",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["develop","test"])
    build(p.parse_args().stage)
