# Reproducing the chiller study

## Explore the results without training

Download the repository and open [dashboard/ChillerScope.html](dashboard/ChillerScope.html) in a browser. It includes a derived replay of 19 lab runs. The [walkthrough](dashboard/README.md) explains the examples. From this directory you can also check the embedded scripts with Node.js using `node dashboard/check_viewer.cjs`.

## Prepare the data

For a full repeat, use a fresh copy of this directory and Python 3.12. The source is Zengrui Tian (2025), [Chiller operation data set, version 1](https://doi.org/10.6084/m9.figshare.28435232.v1). Put the unchanged `ASHRAE RP-1043.zip` in a folder named `RP-1043` beside `rp1043_phase2`. Later extraction steps also read this location. The archive hash and experiment assignments are in [protocol.json](protocol.json). The study excludes raw workbooks, environments and saved models from Git.

Run the following from `rp1043_phase2`. Use a new virtual environment. The example uses PowerShell on Windows. The saved study used CPU and two TensorFlow compute threads. Results may vary with library versions and hardware. Tests that need local artifacts skip when the study has not yet been built.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$env:TF_NUM_INTRAOP_THREADS = '2'
$env:TF_NUM_INTEROP_THREADS = '1'
$env:PYTHONHASHSEED = '42'
python -B prepare.py
python -B verify_source.py
python -B profile_training.py
```

## Train the original models and follow-ups

The commands below require the original dataset and perform training. Stop on any failure. Each stage verifies previous results. The experiment folders record checksums and refuse to overwrite earlier studies. The NIST studies and additional external heat pump comparisons are optional. They are described in the individual reports.

```powershell
python -B run_study.py train
python -B run_study.py test
python -B quality/check_metrics.py
python -B -m improvement.data development
python -B -m improvement.develop
python -B -m improvement.persistence
python -B -m improvement.freeze
python -B -m improvement.data evaluation
python -B -m improvement.evaluate
python -B -m targeted.channels develop
python -B -m targeted.learn
python -B -m targeted.combined
python -B -m targeted.freeze
python -B -m targeted.channels test
python -B -m targeted.score
python -B -m targeted.charge
python -B -m targeted.confirm
python -B -m leakage.develop
python -B -m leakage.validate
python -B -m alarms.compare
python -B -m alarms.robustness
python -B -m diagnosis.train both
python -B -m diagnosis.fit_specialist
python -B -m diagnosis.robustness
```

## Reproduce the thermal trend experiment

Run the following from the project directory after the previous steps. Use a fresh study folder. The two selection commands refuse to overwrite existing results. The first dashboard export supplies the frozen classifier scores for the comparison. The final export below incorporates the new comparison.

```powershell
python -B -m early.develop
python -B -m early.select_trend
python -B -m dashboard.engine --output dashboard/viewer/dist/runs.json
python -B -m early.evaluate
python -B -m early.rotations
python -B -m early.assess
```

The [thermal filter evaluation](reports/CONSISTENCY.md) replays 26 refits on one machine. The first four use saved charge scores. The remaining models are refitted as needed. The earlier [comparison](reports/EARLY.md) covers warning counts, first warnings, confirmation, displayed diagnoses and sensitivity to the selected healthy controls. The optional CSV mode uses the saved primary detector and the selection from `early.select_trend`. The covariance study is needed only for the comparison. The GitHub demo includes the derived results and works offline.

## Rebuild and check the dashboard

```powershell
python -B -m dashboard.engine --output dashboard/viewer/dist/runs.json
python -B -m diagnosis.audit
python -B -m dashboard.standalone
python -B reports/build_combined.py
python -B -m unittest -q
node dashboard/check_viewer.cjs
```

The offline replay contains the saved lab outputs. For new unlabeled files, use the [local CSV app](ingest/README.md) after training. A compatible recording requires 23 sensors, operating status and time. Only open trusted model files. The experimental results come from one laboratory chiller.
