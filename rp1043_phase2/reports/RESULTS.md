# How well did the four models detect mild chiller faults?

**RP-1043 • 22 December 2026 • Fixed comparison, seed 42**

The **supervised LSTM** led both sensor comparisons. With the seven core sensors its average detection rate across the six fault types was **24.38%**. Adding the two water-flow readings raised this to **59.95%**, a gain of 35.57 percentage points.

With nine sensors the LSTM flagged 760 of 1,266 fault windows and 2 of 423 healthy windows. It missed 506 fault windows. Most misses came from low refrigerant charge, condenser fouling and excess charge. It flagged only 8/211 low-charge windows and 33/209 fouling windows.

![Average detection by sensor set and recall for each mild fault](fault_detection.png)

## Main comparison

The primary measure gives each fault type equal weight. Overall recall counts all fault windows together. A false alarm means a healthy window was flagged. All eight models saw the same 1,689 test windows from eight held-out experiments.
### Seven core sensors

| Model | Mean by fault | Overall recall | Precision | F1 | False alarms | False alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| Supervised LSTM | 24.38% | 24.64% | 100.00% | 39.54% | 0/423 | 0.00% |
| LSTM autoencoder | 1.58% | 1.58% | 80.00% | 3.10% | 5/423 | 1.18% |
| Random Forest | 4.15% | 4.19% | 100.00% | 8.04% | 0/423 | 0.00% |
| Isolation Forest | 1.26% | 1.26% | 80.00% | 2.49% | 4/423 | 0.95% |

### Nine sensors including water flow

| Model | Mean by fault | Overall recall | Precision | F1 | False alarms | False alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| Supervised LSTM | 59.95% | 60.03% | 99.74% | 74.95% | 2/423 | 0.47% |
| LSTM autoencoder | 33.73% | 33.57% | 99.07% | 50.15% | 4/423 | 0.95% |
| Random Forest | 25.76% | 25.83% | 99.70% | 41.03% | 1/423 | 0.24% |
| Isolation Forest | 0.95% | 0.95% | 70.59% | 1.87% | 5/423 | 1.18% |

The supervised LSTM exceeded the healthy-only autoencoder by **22.80 percentage points** with seven sensors and **26.22 points** with nine. This comparison changes both the learning objective and access to labels.

The nine-sensor autoencoder caught all 420 reduced-flow windows. It caught just five of the other 846 fault windows. One overall score hides that difference.

## How many windows each detector caught

Each cell gives detected windows divided by the number recorded in that fault run. The six columns cover reduced condenser and evaporator water flow, non-condensable gas, refrigerant overcharge, condenser fouling and low refrigerant charge.

| Model · sensors | Condenser flow | Evaporator flow | Non-condensable gas | Overcharge | Fouling | Low charge |
|---|---:|---:|---:|---:|---:|---:|
| Supervised LSTM · 7 | 45/212 | 0/208 | 212/214 | 51/212 | 4/209 | 0/211 |
| LSTM autoencoder · 7 | 5/212 | 4/208 | 3/214 | 4/212 | 2/209 | 2/211 |
| Random Forest · 7 | 11/212 | 0/208 | 27/214 | 8/212 | 3/209 | 4/211 |
| Isolation Forest · 7 | 2/212 | 3/208 | 3/214 | 3/212 | 3/209 | 2/211 |
| Supervised LSTM · 9 | 212/212 | 207/208 | 213/214 | 87/212 | 33/209 | 8/211 |
| LSTM autoencoder · 9 | 212/212 | 208/208 | 1/214 | 2/212 | 1/209 | 1/211 |
| Random Forest · 9 | 212/212 | 51/208 | 42/214 | 9/212 | 7/209 | 6/211 |
| Isolation Forest · 9 | 2/212 | 2/208 | 1/214 | 2/212 | 3/209 | 2/211 |

## Healthy operation and false alarms

Calibration used the fifth-highest score from 422 healthy validation windows. Only scores strictly above the cutoff trigger an alarm. Each configuration flagged four validation windows, within the 1% target. Thresholds use different score scales.

There were 28.203 hours of observed healthy test coverage. Consecutive alarms count as one burst until an unflagged window, a gap or a new run. Two bursts in this sample do not establish a long-term alarm rate.

| Model · sensors | Cutoff | Healthy run 1 | Healthy run 2 | Bursts | Bursts/hour |
|---|---:|---:|---:|---:|---:|
| Supervised LSTM · 7 | 0.9931995 | 0/212 | 0/211 | 0 | 0.000 |
| LSTM autoencoder · 7 | 0.1407527 | 4/212 | 1/211 | 4 | 0.142 |
| Random Forest · 7 | 0.843165 | 0/212 | 0/211 | 0 | 0.000 |
| Isolation Forest · 7 | 0.6486687 | 2/212 | 2/211 | 2 | 0.071 |
| Supervised LSTM · 9 | 0.8362206 | 1/212 | 1/211 | 2 | 0.071 |
| LSTM autoencoder · 9 | 0.5700292 | 2/212 | 2/211 | 4 | 0.142 |
| Random Forest · 9 | 0.6840119 | 0/212 | 1/211 | 1 | 0.035 |
| Isolation Forest · 9 | 0.6472724 | 3/212 | 2/211 | 3 | 0.106 |

## Additional test metrics

TP and FN count detected and missed fault windows. FP and TN count flagged and correctly cleared healthy windows. ROC AUC and average precision summarize how the scores rank windows across cutoffs. The alarm decisions above use only the frozen validation cutoff.

| Model · sensors | TP | FN | FP | TN | Accuracy | Balanced accuracy | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Supervised LSTM · 7 | 312 | 954 | 0 | 423 | 43.52% | 62.32% | 77.50% | 92.29% |
| LSTM autoencoder · 7 | 20 | 1246 | 5 | 418 | 25.93% | 50.20% | 64.31% | 81.85% |
| Random Forest · 7 | 53 | 1213 | 0 | 423 | 28.18% | 52.09% | 73.95% | 89.73% |
| Isolation Forest · 7 | 16 | 1250 | 4 | 419 | 25.75% | 50.16% | 52.67% | 76.11% |
| Supervised LSTM · 9 | 760 | 506 | 2 | 421 | 69.92% | 79.78% | 88.32% | 96.38% |
| LSTM autoencoder · 9 | 425 | 841 | 4 | 419 | 49.97% | 66.31% | 72.92% | 90.24% |
| Random Forest · 9 | 327 | 939 | 1 | 422 | 44.35% | 62.80% | 78.44% | 92.10% |
| Isolation Forest · 9 | 12 | 1254 | 5 | 418 | 25.46% | 49.88% | 60.59% | 79.25% |

Fault windows make up 74.96% of the test set. A detector that flags everything would reach that same accuracy and trigger on every healthy window. Precision here depends on this unusually high share of fault windows.

## Extra fouling challenge

The separate 6% fouling run has 208 fault windows and no healthy controls. It contributes only a detection fraction. None of these windows entered the six-fault mean.

| Detector | 7 sensors | 9 sensors |
|---|---:|---:|
| Supervised LSTM | 0/208 | 17/208 |
| LSTM autoencoder | 6/208 | 2/208 |
| Random Forest | 7/208 | 9/208 |
| Isolation Forest | 2/208 | 1/208 |

## Pump sensitivity check

We repeated the supervised fits without the old-pump runs fwc40 in training and fwc30 in validation. Test runs stayed fixed. The healthy-only models were already independent of both runs.

| Model · sensors | Original mean | Omitting pump runs | Change in points | False alarms | F1 | Extra fouling |
|---|---:|---:|---:|---:|---:|---:|
| Supervised LSTM · 7 | 24.38% | 33.26% | +8.89 | 1/423 | 50.24% | 1/208 |
| Random Forest · 7 | 4.15% | 1.56% | -2.59 | 0/423 | 3.11% | 2/208 |
| Supervised LSTM · 9 | 59.95% | 57.41% | -2.53 | 2/423 | 72.95% | 4/208 |
| Random Forest · 9 | 25.76% | 25.61% | -0.16 | 1/423 | 40.83% | 8/208 |

Omitting those runs changes both the pump conditions and the number of examples. The difference cannot be attributed to the pump alone.

## Scope and verification

- Each test fault comes from one run on a single laboratory chiller. Consecutive windows are correlated. Each label describes the imposed run condition. These results measure detection during a fault and cannot establish early warning or deployment performance.
- The training set contained 1,692 healthy and 2,316 fault windows. The autoencoder and Isolation Forest used healthy windows alone. The supervised LSTM and Random Forest used both classes. All scaling came from healthy training readings.
- All 12 configurations were trained and calibrated before the first holdout score. Reloading the saved models reproduced validation scores exactly. An independent check verified all 36 score files, including source row identity, thresholds and counts.
- The next research priority is to investigate low charge and fouling using training and validation data. Keep this test result as a fixed baseline. Use fresh independent runs to confirm any later improvement.

[Research design](../RESEARCH.md) · [Data checks](../DATA_CHECKS.md) · [Complete numerical results](comparison.json) · Local experiment folders (generated locally)
