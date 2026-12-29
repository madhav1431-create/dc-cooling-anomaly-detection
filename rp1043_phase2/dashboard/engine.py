"""Rebuild the dashboard replay from the saved detector and original RP-1043 windows."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from alarms.notifications import GapPolicy
from alarms.policy import LIMITS, STRONG
from dataset import CFG, DATA
from evaluation import cutoff
from prepare import digest


CHANNELS = [
    ("TEI", "Evaporator inlet water", "°F"),
    ("TEO", "Evaporator outlet water", "°F"),
    ("TCI", "Condenser inlet water", "°F"),
    ("TCO", "Condenser outlet water", "°F"),
    ("PRE", "Evaporator pressure", "psi"),
    ("PRC", "Condenser pressure", "psi"),
    ("kW", "Electrical power", "kW"),
    ("FWC", "Condenser water flow", "gpm"),
    ("FWE", "Evaporator water flow", "gpm"),
    ("TRC_sub", "Refrigerant subcooling", "°F"),
    ("TEA", "Evaporator approach", "°F"),
    ("TCA", "Condenser approach", "°F"),
    ("TRE", "Evaporating temperature", "°F"),
    ("TRC", "Condensing temperature", "°F"),
    ("Tsh_suc", "Suction superheat", "°F"),
    ("Tsh_dis", "Discharge superheat", "°F"),
    ("T_suc", "Suction temperature", "°F"),
    ("TR_dis", "Discharge temperature", "°F"),
    ("TWEI", "Onboard evaporator inlet", "°F"),
    ("TWEO", "Onboard evaporator outlet", "°F"),
    ("TWCI", "Onboard condenser inlet", "°F"),
    ("TWCO", "Onboard condenser outlet", "°F"),
    ("Amps", "Current", "A"),
]
FAMILIES = {
    "rl": "Refrigerant undercharge",
    "ro": "Refrigerant overcharge",
    "fwc": "Reduced condenser flow",
    "fwe": "Reduced evaporator flow",
    "nc": "Non-condensable gas",
    "cf": "Condenser fouling",
}
CONTROLS = {
    "normal": "Healthy baseline",
    "normal b": "Healthy · Reversed schedule",
    "normal cf4": "Healthy · Control CF4",
    "normal cf2": "Healthy · Control CF2",
    "normal r": "Healthy · Control R",
}
SPLITS = ("test", "stress", "extra", "validation")


def _name(run, family, level):
    if family == "normal":
        return CONTROLS[run]
    severity = f"Level {level}" if family == "nc" else f"{level}%"
    return f"{FAMILIES[family]} · {severity}"


def _verify_file(root, manifest, relative):
    path = root / relative
    key = Path(relative).as_posix()
    if manifest.get(key) != digest(path.read_bytes()):
        raise ValueError(f"Saved model artifact mismatch in {key}")
    return path


def _score(model, d, path):
    # Only the measurement array and continuity keys enter the detector.
    scores = model.scores({k:d[k] for k in ("x", "run", "row", "segment")})
    with np.load(path, allow_pickle=False) as ref:
        for field in ("run", "row", "segment", "family", "level_code", "y"):
            np.testing.assert_array_equal(d[field], ref[field])
        np.testing.assert_array_equal(d["time_s"][:, 0], ref["start_s"])
        np.testing.assert_array_equal(d["time_s"][:, -1], ref["end_s"])
        np.testing.assert_allclose(scores, ref["score"], atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(scores > model.threshold, ref["alarm"])
    return scores


def _replay(part, d, scores, policy, log):
    runs = []
    seen = set()
    policy.reset()
    for i, (run, score) in enumerate(zip(d["run"], scores, strict=True)):
        run = str(run)
        family, level = str(d["family"][i]), int(d["level_code"][i])
        if not runs or runs[-1]["id"] != run:
            if run in seen:
                raise ValueError(f"Noncontiguous run {run}")
            seen.add(run)
            runs.append(dict(id=run, name=_name(run, family, level), split=part,
                             family=family, level=level, date=log[run]["date"], windows=[]))
        if (family, level) != (runs[-1]["family"], runs[-1]["level"]):
            raise ValueError(f"Mixed lab conditions for {run}")
        windows = runs[-1]["windows"]
        x, t = d["x"][i], d["time_s"][i]
        seg = int(d["segment"][i])
        notice = policy.update(score, x, t, run, int(d["row"][i]), seg)
        raw = notice.original
        values = x.astype(float)
        tons = ((values[:, 0] - values[:, 1]) * values[:, 8] / 24).mean()
        # Preserve the recorded onboard means. Mark channels where model preprocessing
        # can substitute the corresponding laboratory thermometer on one or more rows.
        inconsistent = (abs(values[:, 18:22] - values[:, :4]) > 4.).any(axis=0)
        windows.append(dict(
            index=len(windows)+1, start=float(t[0]), end=float(t[-1]), segment=seg,
            score=raw.score, warning=raw.warning, confirmed=notice.gap_confirmed,
            changing=raw.changing, restart=notice.first_after_reset, bypass=raw.bypass,
            count=raw.count, load=round(float(tons), 4), readings=values.mean(axis=0).round(4).tolist(),
            questionable=[CHANNELS[18+j][0] for j in np.flatnonzero(inconsistent)],
        ))
    return runs


def experiment(runs,threshold):
    """Show the comparative study only when the replay matches its recorded inputs."""
    from dataset import HERE
    report=HERE/"reports"/"early.json"
    if not report.is_file():
        return None
    study=json.loads(report.read_bytes())
    if threshold!=study["threshold"] or digest((HERE/"early/guard.py").read_bytes())!=study["guard_digest"]:
        raise ValueError("Rebuild the thermal trend comparison")
    rows=study["runs"]
    for r in runs:
        row=rows[r["id"]]
        windows=r["windows"]
        added=row["guarded_added"]
        if (row["n"]!=len(windows) or row["split"]!=r["split"]
                or row["base"]["primary"]!=sum(w["warning"] for w in windows)
                or row["base"]["confirmed"]!=sum(w["confirmed"] for w in windows)
                or row["guarded"]["primary"]!=row["base"]["primary"]+len(set(added))
                or any(i<1 or i>len(windows) or windows[i-1]["warning"] for i in added)):
            raise ValueError("Stale trend comparison for "+r["id"])
    result=dict(controls=study["controls"],runs={name:{k:row[k] for k in
                ("base","guarded","guarded_added")} for name,row in rows.items()})
    checked=HERE/"reports"/"consistency.json"
    if checked.is_file():
        audit=json.loads(checked.read_bytes())
        if audit["source"]!=digest((HERE/"early/consistency.py").read_bytes()):
            raise ValueError("Rebuild the consistency comparison")
        results=audit["studies"]
        fixed=results["fixed"]["rows"]
        if set(r["run"] for r in fixed)!=set(rows):
            raise ValueError("Incomplete consistency replay")
        for item in fixed:
            rid=item["run"]
            raw=rows[rid]
            if (item["before"]!=raw["guarded"] or item["n"]!=raw["n"] or
                    (not raw["healthy"] and item["before"]!=item["after"]) or
                    item["previous"]-item["checked"]!=len(item["filtered"])):
                raise ValueError("Inconsistent filter comparison for "+rid)
            result["runs"][rid].update(checked=item["after"],filtered=item["filtered"])
        result["checks"]={key:results[key]["controls"] for key in ("charge","rotation","pairs")}
    return result


def build_data():
    """Score every eligible window. Run labels are recorded lab conditions, not diagnoses."""
    from targeted.channels import FIELDS, load
    from targeted.charge import DEST
    from targeted.confirm import Followup
    from diagnosis.replay import Diagnosis

    if FIELDS != [k for k, _, _ in CHANNELS]:
        raise ValueError("Sensor names or order have changed")
    manifest = {k.replace("\\", "/"):v for k,v in json.loads((DEST/"complete.json").read_bytes()).items()}
    for name in ("locked.json", "detector.joblib"):
        _verify_file(DEST, manifest, name)
    model = Followup()
    if model.info["choice"] != "corroborate:0.25":
        raise ValueError("Unexpected primary model")
    log = json.loads((DATA/"runs.json").read_bytes())
    diagnosis = Diagnosis()
    diagnosis.add_specialist()
    grouped = {}
    for part in ("validation", "test", "stress", "extra"):
        d = load(part)
        path = _verify_file(DEST, manifest, f"final/{part}_scores.npz")
        scores = _score(model, d, path)
        if part == "validation":
            healthy = scores[d["y"] == 0]
            np.testing.assert_allclose(cutoff(healthy), model.threshold, atol=1e-12, rtol=1e-12)
            policy = GapPolicy(model.threshold, float(healthy.max()), model.estimators[0]["center"])
        grouped[part] = _replay(part, d, scores, policy, log)
        diagnosis.attach(part, d, grouped[part])
    runs = [r for part in SPLITS for r in grouped[part]]
    if len({r["id"] for r in runs}) != len(runs):
        raise ValueError("An experiment appears in multiple partitions")
    return dict(
        threshold=float(model.threshold), healthy_max=policy.healthy_max,
        nominal_seconds=CFG["nominal_seconds"], window_samples=CFG["steps"],
        source=CFG["source"], model=model.info["choice"], strong=STRONG,
        change_limits=LIMITS.tolist(), flow_center=policy.center.tolist(),
        sensors=[dict(code=k, label=label, unit=unit) for k, label, unit in CHANNELS],
        runs=runs, diagnosis=diagnosis.info, trend=experiment(runs,model.threshold),
    )


def write_output(path, data):
    """Keep a previous good replay intact until the entire replacement is ready."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".replay-", suffix=".tmp",
                                    delete=False, mode="w", encoding="utf-8") as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("Choose a .json replay file")
    data = build_data()
    write_output(args.output, data)
    print(f"Verified {len(data['runs'])} runs and {sum(len(r['windows']) for r in data['runs'])} windows")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
