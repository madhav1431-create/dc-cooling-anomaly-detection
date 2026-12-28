# How much did detection improve for the three weakest faults?

**RP-1043 • Follow-up experiment • 22 December 2026**

The selected Extra Trees model flagged **307 of 632** windows across the three target runs, up from **128** for the original nine-channel LSTM. It made the largest gain on excess refrigerant. It still missed 142 of 211 low-charge windows and 165 of 209 fouling windows. On a separate, milder fouling run, performance decreased.

![Comparison of detection rates and false alarms](improvement.png)

## Paired results

Both models used the same approximately four-minute windows in the main comparison. An alarm marks unusual behaviour during an experiment with a known fault. The binary detector does not identify the cause of that fault.

| Condition | Original LSTM | Selected model | Change in percentage points |
|---|---:|---:|---:|
| Low refrigerant charge | 8/211 · 3.79% | 69/211 · 32.70% | +28.91 |
| Refrigerant overcharge | 87/212 · 41.04% | 194/212 · 91.51% | +50.47 |
| Condenser fouling at 12% | 33/209 · 15.79% | 44/209 · 21.05% | +5.26 |
| **Equal-weight mean across the three** | **20.21%** | **48.42%** | **+28.21** |
| Reduced condenser flow | 212/212 | 208/212 | −1.89 |
| Reduced evaporator flow | 207/208 | 204/208 | −1.44 |
| Non-condensable gas | 213/214 | 211/214 | −0.93 |
| **Equal-weight mean across all six** | **59.95%** | **73.34%** | **+13.40** |

Differences use unrounded values. On the three target runs, 222 windows were newly detected and 43 previously detected windows were missed, a net gain of 179. Across all six, the new detector flagged 930 of 1,266 fault windows, up from 760. F1 rose from 74.95% to 84.70%. Both healthy test runs had zero alarms with the new model, compared with one each before. These runs cover 28.203 hours.

## Where the improvement did not hold

| Check | Original LSTM | Selected model | What to watch |
|---|---:|---:|---|
| Additional 6% fouling run | 17/208 | 1/208 | A milder obstruction remained difficult to detect |
| Reversed-order healthy run | 6/213 · 2.82% | 10/213 · 4.69% | More healthy windows were flagged, in 3 bursts compared with 5 |
| Alternate severe low-charge run | 1/212 | 189/212 | Stronger response to severe undercharge during changing loads |

The last two runs were previously excluded from development and evaluation. They provide a separate check on a reversed operating schedule and a severe, unsteady low-charge condition. Neither is a fresh example of the three mild conditions. The extra 6% fouling run had already been evaluated in the earlier study.

**Interpretation.** This is a follow-up on a known benchmark. The earlier results motivated the choice of faults. Only one experiment exists for each main mild fault on this chiller. Adjacent windows are correlated. No general deployment or early-warning claim follows from these counts. The extra alarms under a changed operating sequence and the weaker 6% fouling result are reasons to retain the original model for comparison.

## Comparison models selected before testing

| Model | Low charge | Overcharge | Fouling | Mean across three | Mean across six | Healthy flags, main | Healthy flags, stress |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original nine-channel LSTM | 3.79% | 41.04% | 15.79% | 20.21% | 59.95% | 2/423 | 6/213 |
| Selected Extra Trees, smoothed deviations | 32.70% | 91.51% | 21.05% | 48.42% | 73.34% | 0/423 | 10/213 |
| Extra Trees, original nine channels and smoothed scores | 18.96% | 99.06% | 32.54% | 50.18% | 75.09% | 0/423 | 16/213 |
| Expanded inputs, average of three model scores | 16.59% | 68.87% | 0.00% | 28.49% | 64.16% | 0/423 | 4/213 |

The nine-channel comparison had the highest three-fault mean on this benchmark, with 318 detections. It flagged fewer low-charge windows and more healthy stress windows than the selected model. We kept the model selected on development data to avoid choosing a winner after inspecting the test results. These configurations change both the input representation and the decision method. The difference cannot be attributed to the extra measurements alone.

## What changed and why

1. **Compare similar operating conditions.** [Wang et al., 2023, equation 5 and section 4.6.1](https://www.mdpi.com/2227-9717/11/8/2323) relate expected chiller behaviour to cooling load and two water temperatures. Our implementation fits a cubic ridge regression on healthy training windows. It predicts typical readings from evaporator leaving temperature, condenser entering temperature and approximate cooling tons. The latter use the evaporator flow times the water temperature drop divided by 24 in the original units. Windows with rapidly changing loads have less influence on this reference fit. All windows remain in the classification and evaluation sets.
2. **Check refrigerant behaviour and heat transfer.** [Bezyan et al., 2026, Figure 12 and the accompanying discussion](https://www.mdpi.com/2079-9292/15/1/208) examine pressure, temperature, approach temperatures, heat balance and measurement uncertainty. We matched nine additional workbook columns to the exact time and row of every baseline reading. The selected detector uses 15 quantities, including condenser pressure, evaporator and condenser flow, power, water temperature rise, approximate energy imbalance, subcooling, two approach temperatures, suction temperature, discharge superheat, liquid-line temperature relative to inlet water, subcooling effectiveness, subcooling minus condenser approach and condenser log mean temperature difference. The extracted columns include calculated quantities and do not all represent independent sensors.
3. **Use only past evidence.** [Nguyen et al., 2026](https://link.springer.com/article/10.1007/s44189-026-00114-5) combine condition-dependent predictions with exponentially weighted residuals. We estimate deviations from the healthy reference, center and scale them using healthy training data, cap extreme magnitudes at four scaled units, and track their direction and size. Each update uses 15% current evidence and 85% of the preceding state. At a clock break or a new run the first window starts a fresh state. The effective half-life is about 4.3 windows, roughly 17 minutes. This introduces memory and potential delay. The source files do not establish a trustworthy onset time for measuring delay.
4. **Fit and calibrate separately.** A supervised Extra Trees classifier with 160 trees uses the smoothed deviations. All 4,008 training windows supplied the binary labels, and the healthy reference saw 1,692 windows. Model inputs exclude the run name, clock, row, fault code and status. Each candidate uses its own fifth-highest healthy validation score as the cutoff. With a strict greater-than comparison the selected model flagged 4/422 healthy validation windows at a threshold of 0.6681746931.

## Model selection and verification

- The 40 settings cover nine-channel and expanded measurements, several supervised classifiers, a directional score, a healthy reference distance, and different ways to smooth measurements or scores. The 40 settings share fitted components. Several exploratory neural networks reached their 150-iteration limit. The selected tree detector does not use those networks.
- Four development checks held out the 20% runs of the three target faults and both flow faults. Each check rotated two different pairs of healthy runs for calibration and evaluation, leaving four healthy training runs. The same fault runs recur across these checks. They are sensitivity checks, not independent replications.
- We chose the ranking rules after inspecting development results and before reading the expanded evaluation inputs. A candidate had to keep the average false-positive rate within 2% across the four development checks and each within 4%, preserve at least 95% recall on the two flow conditions in the average development check and on both flows and gas in validation, and respect the four-alarm validation budget. Ranking used 65% of the mean target recall in the internal checks and 35% of the validation mean. The 1% calibration target stayed the same as in the original comparison.
- The selected configuration and both comparison configurations, thresholds and file checksums were saved before scoring. A second calculation checked the saved scores and decisions for each model and partition, with source alignment, sequence boundaries, threshold ties, false alarms and per-fault metrics. Shortening a series left the earlier predictions unchanged. Replaying the three evaluation sets one window at a time reproduced all 2,322 scores and alarms exactly.

## Files and reproduction

[Model choices and thresholds](results/rp1043-physics-v2/freeze.json) · [Numerical results](results/rp1043-physics-v2/results.json) · [Original benchmark](RESULTS.md) · [Streaming detector](../improvement/detector.py)

Use the Python 3.12 training environment described in the [project instructions](../README.md). Keep the original dataset and fitted LSTM in place. The following commands are for a fresh follow-up directory. For the completed study, run only the final check to verify the saved files.

```powershell
python -B -m improvement.data development
python -B -m improvement.develop
python -B -m improvement.persistence
python -B -m improvement.freeze
python -B -m improvement.data evaluation
python -B -m improvement.evaluate
python -B -m improvement.check
```

Use the original status and continuity checks before calling the detector. Supply 24 readings in the stored column order and pass run and source position for reset logic. Decisions use no future values. The next research priority is repeated, independent low-charge and fouling runs at matched loads, with a separate healthy run whose operating order changes. Test generalization on that new material before considering a switch in the dashboard.
