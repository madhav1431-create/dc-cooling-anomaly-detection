# Diagnosing mild undercharge and condenser fouling

[Compare all runs](combined.csv) · [Scores and confusion matrices](combined.json) · [Retraining checks](thermal_refits.json) · [Open the replay](../dashboard/ChillerScope.html)

**The combined method correctly named 80 more confirmed windows on the main replay.** It kept every diagnosis from the original Extra Trees classifier. The first two warning stages, all sensors, window boundaries and confirmation rules stayed unchanged. The new rule uses findings from these same recordings. Treat the results as exploratory.

![Correct diagnoses, additions, uncertain decisions and missed confirmations on each target run](combined.png)

## Which cases improved?

A window is about four minutes of readings. Each row below represents just one lab recording. Repeated windows can describe the same incident.

| Recorded condition | Windows | Confirmed | Original correct | Combined correct | Combined uncertain | Correct out of all windows |
|---|---:|---:|---:|---:|---:|---:|
| 10% refrigerant undercharge | 211 | 75 | 24 | **53** | 22 | 11.37% → 25.12% |
| 12% condenser fouling | 209 | 145 | 59 | **110** | 35 | 28.23% → 52.63% |
| 6% condenser fouling, extra test | 208 | 30 | 2 | **5** | 25 | 0.96% → 2.40% |

Among confirmed warnings, the combined method named 53 of 75 undercharge windows (70.7%) and 110 of 145 fouling windows (75.9%) correctly. The first two stages left 136 undercharge and 64 fouling windows without a confirmation, limiting how many names can appear. Undercharge alone cannot establish the existence, cause or timing of a leak.

## How the system reaches a decision

1. The original detector flags unusual sensor behavior. A separate confirmation check handles operating changes and gaps. A name stays hidden until that check confirms a warning.
2. The original Extra Trees model ranks healthy operation and six fault types. A name needs a fault in first place, a score of at least 55% and a lead of at least 15 percentage points. Combined keeps names that pass these checks.
3. For an uncertain answer, the thermal specialist, XGBoost and LSTM each give their top choice. At least two must pick the same target fault, either undercharge or fouling. Average the full score vectors of the agreeing models and apply the same score and margin checks. Otherwise keep the original scores and leave the confirmed warning uncertain.
4. The dashboard's **View details** shows the participating models, seven scores and four thermal measurements relative to healthy operation. The deviations provide context. They do not establish causation or individual feature importance. Model scores have no calibration as probabilities of correctness.

## Research and implementation

A study of centrifugal chillers found that subcooling effectiveness can fall during both undercharge and fouling, while condenser log-mean temperature difference tends to move in opposite directions. This informed our choice of paired indicators. [Diagnostic indicators, Table I and pages 395–396](https://www.ijmerr.com/2026/IJMERR-V15N4-391.pdf#page=5)

We compare measurements with healthy behavior at similar water temperatures and cooling loads. This follows work on residuals for chiller diagnosis. [Fault Diagnosis Based on Fusion of Residuals and Data for Chillers](https://www.mdpi.com/2227-9717/11/8/2323) Small changes in water flow can be misleading for blocked tubes. The specialist retains a feature for substantial flow loss and omits the normalized condenser flow deviation from its thermal feature list. [Study of changing operating conditions](https://www.mdpi.com/2079-9292/15/1/208)

The [specialist](../diagnosis/specialist.py) uses 22 thermal signals and their directions at three time scales. These include current residuals and two moving averages that slow down during operating changes. The history is one-sided and resets at gaps. Undercharge and fouling training examples receive two additional copies with thermal residuals scaled to 45% and 70% of the original deviations. This is a modeling assumption, not a simulation of actual fault levels. Synthetic copies appear only during training.

Changing severity between training and testing can reduce performance. [Kim and Kim, 2021](https://www.mdpi.com/1996-1073/14/7/1945) The [selection script](../diagnosis/fit_specialist.py) compared six options on development recordings. It held out multiple complete 20% runs and two healthy runs from a smaller training fit, then used the original validation set with a full training fit. It weighted the two checks 65% and 35%, rewarding correct target names and penalizing wrong names. Candidates had to stay within 2.5 percentage points of baseline validation macro F1 and one point of its healthy naming rate. The winning specialist used augmented examples and XGBoost. It preserved strong existing non-target names.

We saved that specialist before checking it on the original test sets. It gave 17 wrong names on the main replay, including 12 on the undercharge run. We inspected disagreements on the replay and then designed the [combined rule](../diagnosis/combined.py). The combined result therefore needs a fresh evaluation on new data. No model was trained on the main-test readings, and recorded fault names, run IDs, severity and dates are excluded from the predictors.

## Comparisons on identical windows

Accuracy and macro F1 use the highest ranked class on all 1,689 main-test windows, before the alarm display filter. The last three columns count only the 1,058 confirmed windows. Extra Trees was selected for the original four-model benchmark. Combined is the experimental dashboard default for these two mild faults.

| Method | Accuracy | Macro F1 | Correct names | Wrong names | Uncertain |
|---|---:|---:|---:|---:|---:|
| Extra Trees | 81.82% | 79.76% | 836 | 0 | 222 |
| Random Forest | 81.71% | 80.41% | 825 | 41 | 192 |
| XGBoost | 84.37% | 84.58% | 894 | 29 | 135 |
| LSTM | 82.65% | 80.53% | 905 | 16 | 137 |
| Thermal specialist | 85.73% | 84.33% | 940 | 17 | 101 |
| Combined | 86.68% | 86.53% | 916 | 0 | 142 |

The 916 correct names cover 72.35% of the 1,266 actual fault windows. On the validation recordings, Combined gave 1,226 correct and three wrong names. On the stress run with a healthy reversed schedule it retained four wrong undercharge names in one episode, windows 195–198. Across both stress recordings raw accuracy fell from 88.00% to 81.18%, although the post-confirmation totals stayed at 206 correct and four wrong names.

## Additional checks and remaining risk

We repeated training on two different subsets of the original development runs. Each time we refitted the healthy reference and the classifiers, kept the original validation recordings for LSTM early stopping and left the target recordings out of that fit. These are sensitivity checks on familiar data from the same chiller. They score classification in isolation as if **every** window could be named. They do not estimate how many alarms the dashboard would raise.

| Held-out conditions | Correct undercharge | Correct fouling | Healthy windows assigned a fault | All wrong names |
|---|---:|---:|---:|---:|
| 20% undercharge and 20% fouling | 31 → 34 of 212 | 70 → 195 of 212 | 0 → 0 of 848 | 0 → 4 of 1,907 |
| 40% undercharge and 45% fouling | 193 → 198 of 205 | 81 → 209 of 210 | 220 → 342 of 844 | 303 → 426 of 1,889 |

The second fit shows substantial sensitivity to which healthy runs are available. Retain the warning checks and use the system for research. The next meaningful test is a different chiller with matching sensors and new labeled recordings that include healthy changes of load, mild shortages and mild fouling. Test the frozen rule before revising it again.

[Reproduction steps](../REPRODUCE.md) · [Previous four-model study](DIAGNOSIS.md) · [Source dataset](https://doi.org/10.6084/m9.figshare.28435232.v1)
