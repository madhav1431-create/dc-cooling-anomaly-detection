# ChillerScope · Chiller fault detection and diagnosis

**Latest experiment** · The optional thermal consistency filter cut false warnings from 264 to 240 in charge refits and from 87 to 75 with fixed training faults. It preserved every previously detected mild fault window on this chiller. Three additional control comparisons showed no reduction. [Results, research and limitations](reports/CONSISTENCY.md) · [Run counts](reports/consistency.csv)

**Earlier detector** · An optional primary warning rule flagged 93 of 211 mild undercharge windows, up from 75, and 51 of 208 very mild fouling windows, up from 38. Extra false warnings in retraining checks keep the original detector as the default.

[Side-by-side detection results](reports/EARLY.md) · [Primary warning counts](reports/early.csv) · [Four retraining checks](reports/early_rotations.json)

**Fault diagnosis** · The combined classifier correctly named 53 of 211 mild undercharge windows and 110 of 209 fouling windows, up from 24 and 59. The two original warning stages remain unchanged. These results reuse one laboratory chiller and need independent validation.

[Results and limitations](reports/COMBINED.md) · [Scores by run](reports/combined.csv) · [Analyze a CSV locally](ingest/README.md) · [Rebuild the project](REPRODUCE.md)

![Mild fault results before and after combining classifiers](reports/combined.png)

## Explore the dashboard

[Open the ChillerScope dashboard](dashboard/ChillerScope.html) · [Replay guide and verification](dashboard/README.md)

Replay 19 lab experiments with the original anomaly warning, a separate confirmation check and a predicted fault type. The dashboard opens on window 145 of the 12% condenser fouling run. Use **View details** for the seven scores or **Performance → Fault classification** for the original four models, thermal specialist and combined rule.

## Earlier experiments

**Original four classifiers.** Extra Trees won on validation macro F1 (98.29%) in the first comparison. XGBoost led the mild-fault test (84.58% macro F1). Extra Trees named 836 of 1,058 confirmed main-test windows and left 222 uncertain. It produced four wrong names on the separate stress test. These experiments use one chiller.

[Research and evaluation](reports/DIAGNOSIS.md) · [Comparison chart](reports/diagnosis.png) · [Model scores](reports/diagnosis.csv) · [Results by class](reports/diagnosis.json)

**Phase 2 · 22 December 2026 · rp1043-mild-v1**

Can a detector that learns from healthy operation catch mild faults as reliably as a detector trained with fault labels? Both must meet the same false-alarm target on healthy validation data.

**False alarms under changing conditions · 26 December 2026.** Across 12 healthy runs, stricter confirmation cut flagged windows from 254 to 157 of 2,537. It also missed eight more mild undercharge windows and 18 more fouling windows on the main test. Keep the original detector. A second chiller from NIST supported the outlet temperature check only. Full independent validation remains open.

[Alarm comparison and dataset search](reports/ALARMS.md) · [Chart](reports/alarms.png) · [NIST check](reports/ibal_results.json)

**Mild undercharge validation · 23 December 2026.** Keep the previous detector for comparison. Two new candidates caught 72 and 75 of 211 mild windows, versus 75 previously, and increased healthy alarms. Whole-run refits exposed sensitivity to operating conditions. Independent heat-pump experiments tested individual indicators. Full validation on a second compatible chiller remains open.

[Undercharge experiments and validation](reports/LEAKAGE.md) · [Main comparison chart](reports/leakage.png)

**Low charge and fouling.** The previous detector flagged 163 of 209 fouling windows, up from 44, and 75 of 211 low-charge windows, up from 69. Its first low-charge alarm came later. On the reversed healthy schedule it flagged 11 windows, up from 10. These results reuse earlier lab runs and need independent replication.

[Results, research and verification](reports/TARGETED.md) · [Comparison chart](reports/targeted.png) · [Window-by-window detector](targeted/detector.py)

**Follow-up on low charge, overcharge and fouling.** The selected Extra Trees detector flagged 307 of 632 windows across the three target runs, up from 128 for the original LSTM. It missed more of the separate 6% fouling run and raised more alarms on a reversed-order healthy run. These follow-up results use the prior benchmark.

[Follow-up study and limitations](reports/IMPROVEMENT.md) · [Before and after chart](reports/improvement.png)

**Original comparison.** The supervised LSTM led both sensor comparisons among the first four models. With nine sensors it detected 760 of 1,266 fault windows and flagged 2 of 423 healthy windows.

[Model comparison](reports/RESULTS.md) · [Fault detection chart](reports/fault_detection.png) · [All 12 configurations](reports/comparison.json)

[Research and experiment design](RESEARCH.md) · [Data checks](DATA_CHECKS.md) · [Exact run assignment](protocol.json)

| Partition | Lab runs | Healthy windows | Fault windows | Total |
|---|---:|---:|---:|---:|
| Training | 19 | 1,692 | 2,316 | 4,008 |
| Validation | 8 | 422 | 1,268 | 1,690 |
| Mild test | 8 | 423 | 1,266 | 1,689 |
| Extra fouling challenge | 1 | 0 | 208 | 208 |
| **Total** | **36** | **2,537** | **5,058** | **7,595** |

The base study uses seven sensors. A second comparison adds both water flows. Each window contains 24 consecutive measurements from one experiment, about four minutes at the usual sampling rate. A window inherits the experiment's condition. The unit of replication is the run.

## Run the checks with prepared data

Open PowerShell in the folder containing this README. Use an environment with the training dependencies and locally prepared files. All commands in this section are read-only with respect to project inputs and do not train a model.

```powershell
python -B -m unittest -v
python -B verify_source.py
python -B profile_training.py
python -B experiment.py --model lstm_ae --sensors core
python -B experiment.py --model lstm --sensors flows
```

The first command checks the data pipeline and alarm rules. The second checks the original ZIP against every stored sequence. The third prints training-only summaries. The last two commands preview the data each model would receive. Substitute `rf` or `iforest` for a tree baseline. Add `--omit-old-pump` for the supervised sensitivity check.

## Rebuild on a new machine

Use a fresh Python 3.11 or 3.12 environment. Get the original `ASHRAE RP-1043.zip` from the [Figshare release](https://doi.org/10.6084/m9.figshare.28435232.v1). Keep it in a sibling folder named `RP-1043` or pass `--archive` with its path to both preparation and verification. Keep the archive intact. The builder checks its SHA-256 against the protocol before reading any workbook.

```powershell
python -m pip install -r requirements-local.txt
python -B prepare.py
python -B verify_source.py
python -B -m unittest -v
```

The builder refuses to overwrite an existing dataset. For a second build use `prepare.py --out prepared_recheck` and `verify_source.py --prepared prepared_recheck`. Default previews and integration tests use `prepared`. The optional local cache contains a checksum-verified xlrd wheel for this computer. A clean installation can use the pinned dependency directly.

## Files and controls

| File | Purpose |
|---|---|
| `prepare.py`, `workbooks.py` | Read original XLS records in memory and write validated arrays |
| `verify_source.py` | Recreate sequences one row at a time and check them against the stored arrays |
| `dataset.py`, `profile_training.py` | Check file integrity, select permitted windows, calculate healthy training statistics |
| `models.py` | Define the two LSTMs, Random Forest and Isolation Forest |
| `experiment.py`, `evaluation.py` | Prepare a comparison, calibrate a cutoff, count alarms and save results |
| `prepared/runs.json` | Map all 59 workbooks to source paths, experiment log rows and inclusion decisions |
| `prepared/audit.json` | Record counts, source fingerprint and checksums of the six core build files |
| `prepared/source_verification.json`, `prepared/training_profile.json` | Saved outputs of independent verification and training-only analysis on this laptop |

Each `.npz` stores unscaled measurements in `x`, alongside `y` (0 healthy, 1 fault), `run`, `family`, `level_code`, `segment`, `row` and `time_s`. The row points to the first original Excel row, counting the header as row 1. Time restarts across workbooks. Segments restart within each run. Only `x` goes into the detector. Use `allow_pickle=False` when reading arrays.

## Reproduce the experiment

The completed run used Python 3.12.10 on CPU, NumPy 2.5.4, scikit-learn 1.9.1, joblib 1.6.0, TensorFlow 2.21.0, Keras 3.15.1 and xlrd 2.0.2. Install the training dependencies in a separate environment. For an independent repeat, start in a fresh copy with the verified prepared data. The following commands train all 12 configurations first, then load those same saved models for testing. A completed configuration is verified and skipped on repeat invocations.

```powershell
python -B run_study.py train
python -B run_study.py test
python -B quality/check_metrics.py
python -B reports/build_results.py
python -B reports/plot_results.py
```

The last command needs Matplotlib. The original chart used Matplotlib 3.11.2. The first eight configurations cover all four models and both sensor sets. Four more supervised fits check the effect of omitting the old pump runs. The workflow checks that each reloaded model reproduces its validation alarms before scoring the holdouts. Never load untrusted model files. The separate single-model command in `experiment.py` remains a preview unless explicitly asked to fit.

Each completed fit produces a model, settings, preprocessing statistics, threshold, per-window scores, metrics and a completion manifest in a new experiment directory. Incomplete directories lack `complete.json`. An existing directory cannot be overwritten.

Keep raw data, generated arrays, environments and models out of source control. The original M100 study has separate data, labels, timing and software. Its dashboard and results remain separate.
