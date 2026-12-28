# Identifying chiller faults after an alarm

[Open ChillerScope offline](../dashboard/ChillerScope.html) · [Replay walkthrough](../dashboard/README.md) · [Table of results](diagnosis.csv) · [Detailed scores and matrices](diagnosis.json)

**Historical comparison of four classifiers.** Extra Trees was the original default. The [follow-up study](COMBINED.md) describes the current Combined option. Extra Trees had the best validation score under the rule chosen before testing. **XGBoost** classified mild faults best across all windows. **LSTM** produced the most correct fault names once the dashboard's warning and uncertainty checks were applied. Each choice answers a different question.

![Validation versus main test macro F1 and the outcomes of 1,058 confirmed warnings](diagnosis.png)

## What the research suggests

- **Test at a different severity.** Kim and Kim compared Random Forest, extreme gradient boosting and other classifiers on RP-1043 and found that the mix of training severities affected refrigerant fault recognition. We reserved mild runs for the main test. [Kim and Kim, 2021, sections 3–4](https://www.mdpi.com/1996-1073/14/7/1945)
- **Check recent history.** Recurrent networks can use the order of sensor measurements. We included a standalone LSTM to compare that approach with trees. The paper's main architecture combines a convolutional network with a GRU. [Chiller diagnosis with recurrent networks, 2020](https://www.mdpi.com/1424-8220/20/9/2458)
- **Account for the current load.** Chiller diagnosis research has combined measured values with deviations from expected healthy behavior. We reused the project's healthy reference to measure deviations at similar loads and water temperatures. [Fault Diagnosis Based on Fusion of Residuals and Data for Chillers, 2023](https://www.mdpi.com/2227-9717/11/8/2323)
- **Allow an uncertain answer.** An RP-1043 study evaluated ways to withhold unreliable predictions from Random Forest, Extra Trees and neural networks. We report both how often the dashboard gives a name and how often it is right. The numerical display thresholds below are project choices. [Rejection and confidence estimation for building energy systems, 2023](https://www.sciencedirect.com/science/article/abs/pii/S036054422202744X)

The numbers below come from our own runs. Differences in inputs, fault lists, severity and splitting rules prevent a direct ranking against published results.

## How the comparison worked

We used the project's [RP-1043 recordings](https://doi.org/10.6084/m9.figshare.28435232.v1). Each example spans about four minutes, with 24 readings from 23 channels. Complete lab recordings stayed together. The model predicts one of seven conditions per window. It has no separate category for a combination of faults, excess oil or faults outside this list.

| Purpose | Lab runs | Windows | Conditions |
|---|---:|---:|---|
| Train | 19 | 4,008 | Healthy and larger faults, including 20% and 40% charge changes |
| Select a model | 8 | 1,690 | Two healthy runs, 30% faults and gas level 2 |
| Main test | 8 | 1,689 | Two healthy controls, 10% changes in flow and charge, 12% fouling and gas level 1 |
| Extra test | 1 | 208 | 6% condenser fouling |
| Stress test | 2 | 425 | Healthy operation in reversed order and 40% undercharge during unsteady operation |

**Features.** Healthy training windows established expected sensor behavior at comparable load and water temperatures. All models used deviations from that reference, smoothed deviations, their relative pattern, water flow loss and a stability measure. Each prediction uses current and past readings only. History restarts after gaps and at new runs. Run identifiers and timestamps locate boundaries. The model receives no experiment name, recorded condition, severity, absolute date or warning decision as an input.

**Training.** All fits used class-balanced weights and seed 42. Random Forest and Extra Trees each used 300 trees with at least three samples per leaf. XGBoost used 140 boosting rounds and maximum depth four. The LSTM used up to 12 windows, 48 recurrent units, dropout of 0.2 and a 24-unit hidden layer. Epoch 9 gave the highest validation macro F1, and training stopped after epoch 15.

**Selection.** Macro F1 averages the seven class F1 scores, giving each class equal weight. F1 balances how often a predicted class is right with how often the model finds that class. We chose the highest validation macro F1, with accuracy as a tiebreaker. We saved the decision, checksums, training settings and thresholds before loading the test sets for this comparison. Reloaded models reproduced the original validation scores.

## How well did each classifier perform on every window?

These scores use the model's highest-ranked answer even if the dashboard would withhold it. Precision, recall and F1 are macro averages. The main test contains 423 healthy windows and 1,266 fault windows.

| Model | Validation F1 | Test accuracy | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Extra Trees | **98.29%** | 81.82% | **91.92%** | 79.20% | 79.76% |
| LSTM | 96.54% | 82.65% | 87.92% | 80.40% | 80.53% |
| Random Forest | 95.70% | 81.71% | 89.72% | 79.13% | 80.41% |
| XGBoost | 95.68% | **84.37%** | 90.98% | **82.34%** | **84.58%** |

**Where the models struggled.** On the mild undercharge run, Extra Trees called 159 of 211 windows healthy. XGBoost made that mistake in 83 windows. For fouling, Extra Trees called 97 of 209 windows healthy and XGBoost called 72 healthy. Undercharge describes the measured charge state. These experiments cannot establish whether a leak caused it.

| Recorded condition | Windows | Correct top answer, Extra Trees | Correct top answer, XGBoost | Confirmed | Correct name displayed, Extra Trees |
|---|---:|---:|---:|---:|---:|
| Healthy | 423 | 422 | 417 | 0 | — |
| Reduced condenser water flow | 212 | 211 | 212 | 212 | 178 |
| Reduced evaporator water flow | 208 | 206 | 208 | 208 | 203 |
| Refrigerant undercharge | 211 | 36 | 110 | 75 | 24 |
| Refrigerant overcharge | 212 | 199 | 174 | 210 | 193 |
| Condenser fouling | 209 | 110 | 137 | 145 | 59 |
| Non-condensable gas | 214 | 198 | 167 | 208 | 179 |

## What actually appeared on the dashboard?

1. The original primary detector raised a warning on 1,080 main-test windows. The existing secondary check confirmed 1,058. Neither signal depends on the selected classifier.
2. The dashboard shows a name only after confirmation. A fault must have the highest model score, score at least 55% and lead the next class by at least 15 percentage points. A healthy top answer or weak evidence leaves the alarm **Uncertain**. These scores rank possibilities and have not been calibrated as probabilities of a correct diagnosis.
3. The table counts the same 1,058 confirmed windows for all four models. The last column uses all 1,266 actual fault windows, including those missed before diagnosis.

| Model | Named | Correct | Wrong | Uncertain | Correct names / all faults |
|---|---:|---:|---:|---:|---:|
| Extra Trees | 836 | 836 | 0 | 222 | 66.03% |
| LSTM | 921 | 905 | 16 | 137 | **71.48%** |
| Random Forest | 866 | 825 | 41 | 192 | 65.17% |
| XGBoost | 923 | 894 | 29 | 135 | 70.62% |

Extra Trees correctly named 836 fault windows. Another 208 fault windows never reached confirmation, and 222 reached confirmation without a name. Its zero wrong names on the main test therefore cover only part of the problem. The common score threshold can also affect the four models differently.

**Stress test.** Extra Trees named 206 windows correctly on the unsteady undercharge run. On the healthy reversed schedule it incorrectly reported undercharge in four consecutive windows, 195–198. Those windows belong to one alarm episode. All four classifiers gave four wrong names on the stress test.

**Extra test.** At only 6% fouling, just 30 of 208 windows reached confirmation. Extra Trees named two correctly and left 28 uncertain. XGBoost named four correctly. This is a substantial limitation for early warning. Neither this set nor the stress set includes all seven classes, so their scores cannot be compared directly to the main seven-class F1.

## What remains unproven

This is a replay of experiments from one laboratory chiller. Nearby windows are related, and the main test has just one run per fault type. These runs were kept out of classifier training and selection, but earlier project work on detection examined the same recordings. The test is an internal comparison. It does not establish performance on another machine, new sensors, concurrent faults or real-time operation. A credible follow-up would freeze the models and display rules, then test them on new labeled runs covering several loads, particularly mild undercharge and fouling. Count wrong diagnoses per incident as well as per window.

## Reproduce and verify

The [training code](../diagnosis/train.py), [features and display rules](../diagnosis/recipe.py), [dashboard integration](../diagnosis/replay.py) and [independent calculation of metrics](../diagnosis/audit.py) are in the project. The saved local models are in `experiments/rp1043-diagnosis`. The [detailed results](diagnosis.json) include the split names, class order, scores, confusion matrices, versions and LSTM training history. The [CSV](diagnosis.csv) stores fractions from 0 to 1.

From the project root, with existing verified data and model files, run these checks without retraining. Use the [dashboard guide](../dashboard/README.md) for rebuilding the replay. The chart requires Matplotlib.

```powershell
python -B -m diagnosis.audit
python -B -m unittest -q
node dashboard/check_viewer.cjs
python -B reports/build_diagnosis.py
```

For a separate repeat, use the verified prepared arrays and [training dependencies](../requirements-diagnosis.txt). Choose a fresh output directory. The program refuses to overwrite a completed study.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$env:TF_NUM_INTRAOP_THREADS = '2'
$env:TF_NUM_INTEROP_THREADS = '1'
$env:PYTHONHASHSEED = '42'
python -B -m diagnosis.train train --output .local/repeat-diagnosis
python -B -m diagnosis.train evaluate --output .local/repeat-diagnosis
```
