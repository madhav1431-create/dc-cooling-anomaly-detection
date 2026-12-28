# Can persistent readings help us detect mild chiller faults?

**Keep the original detector as the default.** The optional thermal trend rule picked up 18 more windows with 10% refrigerant undercharge and 13 more with 6% condenser fouling. It also raised more false warnings when the training runs changed. It did not bring the first warning forward on either run.

## Primary warnings side by side

Each window contains 24 successive readings, about four minutes. Each condition below is one recorded experiment. Several windows can describe the same incident.

| Lab condition | Original | Trend alone | Trend with thermal check | Guarded gain | First warning in both versions |
|---|---:|---:|---:|---:|---:|
| 10% refrigerant undercharge | 75/211 (35.5%) | 99/211 | **93/211 (44.1%)** | +18 | 8 |
| 6% condenser fouling, extra run | 38/208 (18.3%) | 51/208 | **51/208 (24.5%)** | +13 | 11 |
| 12% condenser fouling | 163/209 (78.0%) | 176/209 | **174/209 (83.3%)** | +11 | 9 |
| All main test fault windows | 1,080/1,266 (85.3%) | 1,117/1,266 | **1,109/1,266 (87.6%)** | +29 | — |

The main test excludes the extra 6% experiment. Undercharge produced six warning episodes with each method. Very mild fouling went from seven episodes to eight. The original scores and decisions remain available. A longer warning can raise window coverage even if it never identifies a new incident. The recordings do not provide a measured leak onset.

The [RP-1043 archive](https://doi.org/10.6084/m9.figshare.28435232.v1) identifies the extra experiment as 10 plugged tubes out of 164 in `Chiller Data/read me first.xls`, Sheet1, row 42. The separate `normal cf6` run is healthy. The 6% case is milder than the 12% first level used in [this published chiller comparison, Table 1](https://www.sciencedirect.com/science/article/pii/S0140700725000854).

## From warning to fault name

The secondary confirmation logic and Combined classifier are identical in both comparisons. We replayed them on each primary warning sequence. New primary warnings can affect confirmation of later windows. A confirmed fault can remain uncertain.

| Condition | Confirmed before → after | Correct names before → after | Uncertain after | Incorrect names after |
|---|---:|---:|---:|---:|
| 10% undercharge | 75 → 91 | 53 → 69 | 22 | 0 |
| 6% fouling | 30 → 41 | 5 → 6 | 35 | 0 |
| 12% fouling | 145 → 160 | 110 → 116 | 44 | 0 |

For very mild fouling, only six windows received the correct name. More warnings alone do little to explain the cause in this case. The unchanged healthy stress run still received four incorrect fault names.

## False warnings on healthy data

| Healthy evaluation | Original | Trend alone | Trend with thermal check |
|---|---:|---:|---:|
| Calibration | 4/422 | 4/422 | 4/422 |
| Main test | 0/423 | 0/423 | 0/423 |
| Reversed schedule stress test | 11/213 | 11/213 | 11/213 |
| Four earlier charge refits, 12 healthy runs | 254/2,537 (10.01%) | 316/2,537 | 264/2,537 (10.41%) |

The calibration target of at most 1% does not hold across healthy runs. Ten extra false warnings remained in the charge refits. Six came from `normal r`, three from `normal cf` and one from `normal r1`. With the 10% charge level held out, that refit improved from 72 to 77 out of 211. The [charge refits](LEAKAGE.md) change both the charge training examples and the controls. We reused their saved baseline scores after checking alignment and refitted the healthy reference and trend limit separately in each fold.

## Four additional retraining checks

We refitted the base detector four times, keeping all three mild target experiments out of training and calibration. The remaining fault training set stayed fixed. Each model used six healthy training runs, three for calibration and three for testing. The same 12 controls as above are counted once in each study. Do not pool these two studies.

| Healthy group held out | 10% undercharge | 6% fouling | 12% fouling | False warnings |
|---|---:|---:|---:|---:|
| 1 | 77 → 81 | 29 → 36 | 153 → 172 | 0 → 0 |
| 2 | 23 → 25 | 0 → 0 | 24 → 45 | 0 → 0 |
| 3 | 71 → 74 | 65 → 78 | 172 → 172 | 44 → 52 |
| 4 | 79 → 93 | 130 → 154 | 195 → 195 | 32 → 35 |

The guarded rule helped undercharge in all four fits. Both detectors missed the whole 6% recording in group 2. Healthy warnings rose from 76 to 87 of 2,537 (3.00% to 3.43%). These four fits reuse the same target recordings and cannot establish performance on a second machine.

## How we built and checked it

1. We tried load-matched deviations in 18 thermal signals, including changes in combinations that usually vary little during healthy operation. This was inspired by [residual-space detection of incipient chiller faults](https://www.sciencedirect.com/science/article/abs/pii/S0378778815304813). The selected covariance score added zero warnings on the mild runs. The implementation uses a regularized distance and moving average. It does not reproduce the paper's SVDD model.
2. We adapted the [one-sided cumulative sum idea](https://www.itl.nist.gov/div898/handbook/toolaids/pff/pmc.pdf#page=67) to recent primary scores. Normalize by the original cutoff of 0.483652, cap at 1.25 and subtract 0.95. Keep the largest positive sum ending at the current window over at most 24 windows. It must exceed both the healthy calibration peak and 0.60. The current original score must also exceed 75% of the cutoff. The limit excludes isolated spikes and pairs. Of 36 combinations, 14 met the development false-warning constraints. The ranking used gains on both fault families and penalized extra healthy warnings.
3. After inspecting mistakes, we added a thermal check. [Chiller research using moving averages of residuals](https://www.sciencedirect.com/science/article/abs/pii/S1359431112006424) informed the smoothing. Compare current sensor behavior with healthy operation at similar load and water temperatures. Undercharge evidence requires lower subcooling effectiveness, compressor temperature rise and power per ton. Fouling evidence requires higher condenser temperature difference, water temperature rise and power per ton. All three deviations in either group must agree and average more than half a robust scale unit in that direction. These are exploratory project rules. Neither test independently names a fault.
4. Both checks use only past and current data. A timing break, segment change, missing window or new run resets the added history. Original warnings are preserved. Additional scores are capped at 0.79, below the 0.80 strong-warning shortcut. Scores express evidence strength and have no calibration as probabilities. The trend mode still passes through the existing secondary check.

**Limitations and next experiment.** We inspected these recordings before designing the thermal check. The comparison is exploratory and uses one chiller. Freeze the method and obtain new healthy, mild undercharge and mild fouling recordings under varied loads, including measured onset and recovery times. Evaluate false episodes, detection delay and recovery time before considering a default change.

[Run counts](early.csv) · [Window numbers and charge refits](early.json) · [Four new fits](early_rotations.json) · [Source](../early/guard.py) · [Reproduction guide](../REPRODUCE.md) · [CSV app](../ingest/README.md)
