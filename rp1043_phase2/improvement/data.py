"""Extract additional physical measurements at the exact source rows of the v1 windows."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import CFG, HERE, DATA, load_split
from prepare import DEFAULT_ZIP, data_mask, digest, numeric, window_index, write_json
from workbooks import xlrd

OUT = HERE / "prepared_physics"
ADD = ["TRC_sub", "TEA", "TCA", "TRE", "TRC", "Tsh_suc", "Tsh_dis", "T_suc", "TR_dis"]
BASE = CFG["features"]
FIELDS = BASE + ADD
STRESS = {"normal b": "normal", "rl40 alt--many unsteady tests": "rl"}
FROZEN = HERE / "experiments" / "rp1043-physics-v2" / "freeze.json"


def get_run(z, entry):
    book = xlrd.open_workbook(file_contents=z.read(entry["path"]), on_demand=True)
    try:
        return numeric(book.sheet_by_name("Complete Data Set"), ["Time", "Unit Status", *FIELDS])
    finally:
        book.release_resources()


def extend(z, manifest, part):
    d = load_split(part)
    extra = np.empty((*d["x"].shape[:2], len(ADD)), dtype="<f4")
    for name in sorted(set(d["run"])):
        source = get_run(z, manifest[name])
        idx = d["run"] == name
        rows = d["row"][idx, None] - 2 + np.arange(CFG["steps"])
        w = source[rows]
        np.testing.assert_array_equal(w[:, :, 0], d["time_s"][idx])
        np.testing.assert_array_equal(w[:, :, 2:2+len(BASE)].astype("<f4"), d["x"][idx])
        if not data_mask(source[:, :2+len(BASE)], CFG)[rows].all():
            raise ValueError(f"An ineligible row was added to {name}")
        extra[idx] = w[:, :, 2+len(BASE):]
    return {"additional": extra}


def stress(z, manifest):
    pieces = []
    for name, family in STRESS.items():
        if manifest[name]["split"] != "excluded":
            raise ValueError("A stress run overlaps an earlier partition")
        a = get_run(z, manifest[name])
        ix, segment = window_index(a[:, 0], data_mask(a[:, :2+len(BASE)], CFG), CFG)
        if len(ix) == 0:
            raise ValueError(f"No usable sequences in {name}")
        pieces.append(dict(x=a[ix, 2:].astype("<f4"), row=ix[:, 0]+2, segment=segment,
                           y=np.full(len(ix), int(family != "normal"), dtype=np.int8),
                           family=np.full(len(ix), family), run=np.full(len(ix), name),
                           level_code=np.full(len(ix), 0 if family == "normal" else 40),
                           time_s=a[ix, 0]))
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def load(part):
    path = OUT / (part + ".npz")
    check = json.loads(path.with_suffix(".json").read_bytes())
    if check["sha256"] != digest(path.read_bytes()) or check["fields"] != FIELDS:
        raise ValueError("Measurement cache changed")
    with np.load(path, allow_pickle=False) as cache:
        if part == "stress":
            return {key: cache[key] for key in cache.files}
        d = load_split(part)
        if check["v1_sha256"] != digest((DATA / path.name).read_bytes()):
            raise ValueError("Baseline cache changed")
        d["x"] = np.concatenate([d["x"], cache["additional"]], axis=-1)
        return d


def build(stage):
    if stage == "evaluation" and not FROZEN.is_file():
        raise ValueError("Freeze the development comparison before building evaluation data")
    if digest(DEFAULT_ZIP.read_bytes()) != CFG["archive_sha256"]:
        raise ValueError("Unexpected archive")
    manifest = json.loads((DATA / "runs.json").read_bytes())
    groups = ("train", "validation") if stage == "development" else ("test", "extra", "stress")
    OUT.mkdir(exist_ok=True)
    with ZipFile(DEFAULT_ZIP) as z:
        for part in groups:
            path = OUT / (part + ".npz")
            if path.exists():
                load(part)
                continue
            payload = stress(z, manifest) if part == "stress" else extend(z, manifest, part)
            x = payload["x"] if part == "stress" else payload["additional"]
            if not np.isfinite(x).all():
                raise ValueError(f"Missing additional measurements in {part}")
            np.savez_compressed(path, **payload)
            audit = dict(fields=FIELDS, windows=len(x), readings=len(x)*CFG["steps"],
                         sha256=digest(path.read_bytes()), source=CFG["archive_sha256"],
                         v1_sha256=None if part == "stress" else digest((DATA / path.name).read_bytes()))
            write_json(path.with_suffix(".json"), audit)
            print(part, len(x), "verified windows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["development", "evaluation"])
    build(p.parse_args().stage)
