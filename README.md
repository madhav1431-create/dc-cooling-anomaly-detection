# Cooling anomaly detection and chiller fault diagnosis

Phase 1 explores anomaly detection on Marconi100 supercomputer telemetry. Phase 2 uses labeled ASHRAE RP-1043 chiller experiments to detect warnings, confirm them and identify six fault types.

## FrostByte · Chiller transfer study

Can the same warning system work on a different chiller? An RP-1043-only snapshot model flagged **993 of 1,000 healthy FrostByte readings**. We adapted a separate detector using eight temperatures, 50 labeled FrostByte examples and 10 additional healthy readings per fit. The original RP-1043 detector remains the default.

| Repeat test on clean snapshots | Guarded v4 | Sensitive v4 | Improved v5 |
|---|---:|---:|---:|
| Mild condenser flow faults correctly named and flagged | 20.34% | 32.40% | **32.47%** |
| All faulty readings flagged | 95.41% | 96.11% | **96.12%** |
| Healthy readings flagged | 0.41% | 1.15% | **0.00%** |

Each column averages 60 matched evaluations on the same 1,624 readings. **Most mild faults still went undetected.** In a separate stress test of the saved v5 model, simulated sensor noise of 0.02 °C standard deviation raised the healthy alarm rate to 1.14%. These results do not establish a field false-alarm guarantee.

[Run the dashboard and try a sample](frostbyte/README.md) · [Compare all stages](frostbyte/paper/README.md) · [Check sensor sensitivity](frostbyte/validation/README.md) · [Reproduce the experiments](frostbyte/REPRODUCE.md)

## Phase 2 · ChillerScope

### How the detectors compare

**The original detector remains the default.** The optional filter checks for conflicting temperature and heat flow readings before passing a warning to the confirmation step. It kept every fault window the earlier thermal trend detector caught in the replay and 26 retraining runs. False warnings fell in two of five retraining comparisons.

#### Fault windows flagged

| Recorded condition | Original | Thermal trend | Trend with filter |
|---|---:|---:|---:|
| 10% refrigerant undercharge | 75/211 (35.5%) | 93/211 (44.1%) | **93/211 (44.1%)** |
| 6% condenser fouling | 38/208 (18.3%) | 51/208 (24.5%) | **51/208 (24.5%)** |
| 12% condenser fouling | 163/209 (78.0%) | 174/209 (83.3%) | **174/209 (83.3%)** |

Each row represents one lab recording. A window lasts about four minutes. The first warning arrived at the same time in all three versions. The thermal trend column uses the earlier detector with its thermal check enabled.

Detecting a fault and naming it are separate steps. On the three runs above, the original detector led to 53, 5 and 110 correct names, respectively. Both trend versions led to 69, 6 and 116. For 6% fouling, only 6 of the 51 flagged windows received the correct name.

#### False warnings on healthy windows

| Evaluation | Original | Thermal trend | Trend with filter |
|---|---:|---:|---:|
| Main test | 0/423 | 0/423 | **0/423** |
| Reversed operating schedule | 11/213 | 11/213 | **7/213** |
| Retraining with different charge levels | 254/2,537 | 264/2,537 | **240/2,537** |
| Retraining with fixed fault examples | 76/2,537 | 87/2,537 | **75/2,537** |

On the reversed schedule, all four warning episodes still started. The filter shortened one episode and reduced confirmed false warnings from four windows to zero. In three other retraining comparisons, the healthy controls stayed at 293/5,074, 190/2,537 and 292/2,537. These checks reuse recordings from one chiller. The results need independent validation.

[Full filter comparison](rp1043_phase2/reports/CONSISTENCY.md) · [Per-run CSV](rp1043_phase2/reports/consistency.csv) · [Original trend study](rp1043_phase2/reports/EARLY.md)

Choose **Performance → Detection** in the offline replay. Select **Stress test → Inspect window 195** to see a filtered warning, or **Extra test** for 6% fouling. The [local CSV app](rp1043_phase2/ingest/README.md) lets you switch the detector and filter on or off.

### Fault diagnosis and replay

[Dashboard guide](rp1043_phase2/dashboard/README.md) · [Research report](rp1043_phase2/reports/COMBINED.md) · [Run-level scores](rp1043_phase2/reports/combined.csv) · [Reproduce the study](rp1043_phase2/REPRODUCE.md)

**Try the demo.** Download the repository, then open `rp1043_phase2/dashboard/ChillerScope.html` in a browser. Select **View details** to see why the models named condenser fouling. Open **Performance → Fault classification** to compare the methods or replay an undercharge example. You can try the demo offline without Python, a GPU or the original data. The optional [local CSV application](rp1043_phase2/ingest/README.md) requires trained models.

![Correct fault names and missed confirmations on three mild runs](rp1043_phase2/reports/combined.png)

The combined rule increased correct names from 24 to 53 of 211 undercharge windows and from 59 to 110 of 209 fouling windows. The dashboard named 916 of 1,266 actual fault windows correctly on the main replay. It kept the primary warning and confirmation checks unchanged.

**Limits.** These are four-minute windows from one research chiller. The combined method was developed after inspecting earlier test results. The original detector and the earlier trend mode each produced four incorrect names on consecutive healthy windows in the stress test. Reliable diagnosis on other machines is still an open question.

The [Phase 2 directory](rp1043_phase2/) includes the comparison of supervised and unsupervised detectors, the four original classifiers, the thermal specialist and the combined rule. The [source recordings](https://doi.org/10.6084/m9.figshare.28435232.v1) and fitted models are excluded from this repository.

---

## Phase 1 · Marconi100 anomaly detection

An LSTM autoencoder that learns what normal sensor behaviour looks like on nodes of a real supercomputer
and flags 6-hour windows that look unusual. It is evaluated against recorded Nagios health alerts.
The project also contains a sensor-selection study (1 to 22 sensors), a supervised-LSTM comparison and a
Streamlit replay dashboard.

### Key findings

1. **A few fan and ambient sensors work better than all 22 sensors.** On held-out nodes, a 7-sensor model had
   about twice the precision and less than half the false alarms of the 22-sensor model, while catching the same
   number of alert episodes (table below).
2. **Fan sensors are the best single inputs.** Power sensors gave the most false alarms (about 430 to 720 alarm
   bursts, against 80 to 110 for fans), probably because power follows the workload.
3. **A supervised LSTM did not generalise.** Trained on labeled windows (one sensor, and all 22 sensors), its
   validation PR-AUC stayed near the random level and its ROC-AUC on held-out nodes was below 0.5.
4. **The labels are the bottleneck.** The labels are Nagios health alerts, not confirmed cooling faults. About half
   of the test alert episodes were never detected by any model.
5. **Accuracy is misleading here.** About 99% of windows are normal, so "always predict normal" already scores
   98.3% to 99.5%. Precision, recall, false alarms and episodes caught are the metrics that matter.
### Data

- **Source:** the public CINECA Marconi100 (M100) telemetry dataset. See the [M100 ExaData paper](https://www.nature.com/articles/s41597-023-02174-3) and [time-aggregated anomaly detection data](https://zenodo.org/records/7541722).
- **Scope:** rack 0, nine nodes with few alerts: 7, 8, 9, 10, 11, 13, 14, 16, 17. Sampling interval: 15 minutes.
- **22 sensor columns:**
| Group | Columns |
|---|---|
| Ambient (1) | `ambient` |
| Fan speeds (8) | `fan0_0`, `fan0_1`, `fan1_0`, `fan1_1`, `fan2_0`, `fan2_1`, `fan3_0`, `fan3_1` |
| Temperatures (7) | `p0_vdd_temp`, `p1_vdd_temp`, `dimm_temp`, `p0_core_temp`, `p1_core_temp`, `gpu_core_temp`, `gpu_mem_temp` |
| Power (5) | `p0_power`, `p1_power`, `total_power`, `ps0_input_power`, `ps1_input_power` |
| Other (1) | `fan_disk_power` |

- **Labels:** Nagios health-alert states: 0 (OK), 2 (CRITICAL), 3 (UNKNOWN), NA. These meanings are inferred
  and not confirmed. A window counts as anomalous if any of its 24 steps is state 2. Windows containing state 3 or NA
  are dropped from evaluation.
- The raw data is large and is **not included** in this repository.
### Method

- **Windows:** 24 consecutive steps (6 hours), contiguous in time. Stride 4 for training and validation, stride 2 for test.
- **Split:** chronological 70% / 10% / 20% per node (train / validation / test).
  Window counts: train 104,640 (2,716 anomalous, 143 episodes), validation 18,214 (288, 35 episodes),
  test 72,252 (761, 31 episodes).
- **Preprocessing:** forward-fill up to 4 steps. The scaler is fit on **normal training rows only** and the result is
  clipped to ±5.
- **Model:** `LSTM(64) → Dense(16) → RepeatVector(24) → LSTM(64, return_sequences) → TimeDistributed(Dense(k))`.
  Adam (lr 1e-3), MSE loss, batch size 256, early stopping (patience 5, best weights restored), seed 42.
  Trained on normal windows only.
- **Anomaly score:** mean squared reconstruction error of a window.
- **Alarm threshold:** the 99th percentile of validation scores (95th also available). It is **never** taken from test data.
- **Metrics:** ROC-AUC, PR-AUC (random baseline = anomaly rate), precision, recall, F1, confusion counts, and
  episode-level results: alert episodes with at least one alarm inside, and "false alarm bursts" (runs of consecutive
  alarms with no recorded alert).
### Results

#### 1. Original model (all 22 sensors, whole test set, 99th-percentile threshold)

| Score | ROC-AUC | PR-AUC | Episodes caught | Precision | False bursts |
|---|---|---|---|---|---|
| Full 22-sensor score | 0.787 | 0.0581 (random 0.0105) | 14/31 | 0.062 | 468 |
| Cooling-only score (16 sensors) | n/a | 0.0794 | 14/31 | 0.077 | 324 |

#### 2. Sensor study

Each row is a **separate model trained only on those sensors**. A first attempt to select sensors on one half of the
test period failed, because almost all anomalies sit late in the period. The study instead selects on nodes
11, 13, 14, 16, 17 ("selection nodes", 16 episodes) and reports on nodes 7, 8, 9, 10 ("report nodes", 15 episodes).
Sensors are added best-first: `fan3_1`, `fan1_1`, `fan1_0`, `ambient`, `fan2_1`, `fan2_0`, `fan3_0`, `p1_vdd_temp`.

Report nodes (always-normal accuracy: 98.28%):

| Sensors | Precision | Recall | Episodes | False bursts | False positives (windows) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| 1 (`fan3_1`) | 15.7% | 41.8% | 9/15 | 99 | 1,247 | 0.774 | 0.0853 |
| 7 (fans + ambient) | 18.3% | 43.6% | 9/15 | 91 | 1,087 | 0.725 | 0.1003 |
| 16 cooling sensors | 10.2% | 42.4% | 9/15 | 171 | 2,072 | 0.782 | 0.1421 |
| All 22 | 10.1% | 43.4% | 8/15 | 241 | 2,143 | 0.807 | 0.1033 |

More sensors did not catch more episodes and roughly doubled the false positives. Neighbouring rows differ by
amounts within training noise (a 3-sensor run collapsed to 2.2% precision; a repeat of a single-sensor model changed
its PR-AUC from 0.073 to 0.054 with the same seed, because GPU training is not perfectly repeatable).

**Final saved model (7 sensors, retrained and used by the dashboard):**
report nodes: ROC 0.724, PR 0.1004, precision 17.9%, recall 43.6%, 9/15 episodes, 93 false bursts;
selection nodes: ROC 0.667, PR 0.0705, precision 6.3%, recall 5.4%, 5/16 episodes, 33 false bursts.

#### 3. Supervised LSTM vs autoencoder

A supervised LSTM classifier (anomaly weight about 6, Adam, up to 50 epochs, early stopping on validation PR-AUC)
was trained on labeled windows. Early stopping ended training at 20 and 21 epochs.

| Report nodes | Autoencoder | Supervised (`fan1_1`) | Autoencoder (22) | Supervised (22) |
|---|---|---|---|---|
| Precision | 16.0% | 1.8% | 10.1% | 6.6% |
| Recall | 42.4% | 17.4% | 43.4% | 6.5% |
| ROC-AUC | 0.793 | 0.384 | 0.807 | 0.322 |
| PR-AUC | 0.1267 | 0.0402 | 0.1033 | 0.0259 |

Validation PR-AUC stayed at 0.015 to 0.027 (random 0.0158) while training PR-AUC reached 0.56: the supervised model
memorised the training period. Alert frequency also drops over time (2.6% of windows in training, 1.6% in
validation, 1.05% in test), so the alerts may change or may not be tied to these sensors.

### Dashboard

`dashboard/app_v2.py` (Streamlit) replays the test period of each node. It is a **replay of recorded data, not
live monitoring**.

- **Replay tab:** NORMAL / POSSIBLE ANOMALY status, score chart with the threshold, recorded alerts, latest sensor
  readings and each sensor's share of the score.
- **Detector performance tab:** accuracy, precision, recall, F1, false positives and the other confusion counts as
  percentages, for one node, the report nodes, the selection nodes or all nodes. A threshold control (99th / 95th
  percentile) shows the precision/recall trade-off.
- **Sensor study tab:** results of the separate models trained on one sensor or on several sensors.
Replay metrics use every 15-minute window, so they differ slightly from the official evaluation numbers above.
`dashboard/app.py` is the earlier, more complex draft.

### Repository layout

```
dashboard/   Streamlit apps (app_v2.py is the current one)
models/      lstm_ae.keras (22-sensor model), final7.keras + final7_meta.json (final 7-sensor model,
             scaler values and thresholds)
notebooks/   cooling_analysis.ipynb and sensor_study.ipynb (Phase 1 analysis and scoring)
outputs/     result tables (sensor study, single-sensor results, event-level results, thresholds)
lstm_threshold_results.csv, node10_error_plot.png   early results
```

Not in the repository: the raw M100 data and the processed parquet files (too large, listed in `.gitignore`).

### Reproducing

Environment used: Windows 11, Python 3.12, TensorFlow 2.21, pandas 3.0, Streamlit, Altair, scikit-learn.
The sensor study was run on a Colab T4 GPU. A requirements file is not included yet.

1. Obtain the M100 data for rack 0 and build the reduced table of the 9 nodes and 22 sensors.
2. Preprocess, window and split as described under *Method*.
3. Train the autoencoder (or the per-sensor models) and score the validation and test windows.
4. Run the dashboard: `python -m streamlit run dashboard/app_v2.py` (needs `data/dashboard_final7.parquet`,
   built from the final 7-sensor model).
### Limitations

- The labels are health alerts, **not confirmed cooling faults**. "Possible anomaly" only means "unusual compared
  with this node's normal behaviour".
- Small test sets (31 episodes in total, about 15 per node group) and **one training run per model**: small
  differences are within noise. The study is exploratory.
- Node 10 holds most of the anomaly windows in the report group, so window-based numbers there are dominated by it.
- The node split reduces, but does not remove, optimism: nodes share the same rack and period.
- Both the autoencoder and the supervised LSTM stayed weak on this dataset. The data, not epochs or tuning,
  appears to be the limit.

## Next research question

Can the same frozen decision rule generalize to a second chiller at low fault severity and during changing loads?
