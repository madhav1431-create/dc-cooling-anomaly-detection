# FrostByte validation

**The new rule improved warnings for mild condenser flow reduction on clean data. It failed the 1% false-alarm target under several simulated sensor errors.** Keep the model in research use. The strongest next check is to measure sensor uncertainty and retest on independently collected healthy and mild-fault trials at several loads.

[Independent validation plan](NEXT_STUDY.md) · [Study design](DESIGN.md) · [Paired results](paired.csv) · [Temperature stress tests](stress.csv) · [Reproduction code](validate.py)

## Paired comparison on clean readings

The earlier guarded rule (v4) and the updated rule (v5) saw the same examples within each draw. All draws used the same 1,624 main-test snapshots, including 288 healthy readings and 73 lowest-severity reduced condenser flow cases. A correct mild warning requires both an alarm and the right fault name. Reviews do not count.

| Main-test measure | v4 | v5 | v5 minus v4, percentage points | 95% seed bootstrap interval, points |
|---|---:|---:|---:|---:|
| Correct mild warnings | 20.34% | 32.47% | +12.12 | +7.65 to +16.55 |
| Alarms on healthy readings | 0.41% | 0.00% | −0.41 | −0.53 to −0.27 |
| All faults detected | 95.41% | 96.12% | +0.71 | +0.46 to +0.94 |

The main study reserved these 12 new training seeds for a repeat check after fixing the rules. Correct mild warnings improved in 53 of 60 matched draws, tied in two and decreased in five. Differences use the unrounded rates. We averaged the five healthy calibration orders within each training seed and resampled the 12 paired seed means with replacement 20,000 times. The interval spans the 2.5th to 97.5th percentiles of those means.

**These intervals quantify sensitivity to training samples for the five calibration orders used here.** They do not measure uncertainty over new machines, new fault events or future temperature conditions. The same test rows recur in every draw. Even with independent healthy trials, 0 alarms on 288 readings would give a one-sided 95% exact upper bound of about 1.035% (1 − 0.05 raised to the power of 1/288). The dataset does not establish that independence.

The three inlet pairs in this test contributed unequally. Dropping each pair from the evaluation in turn gave the following changes. The fitted models stayed fixed.

| Omitted evaporator / condenser inlet pair | Remaining mild cases | v5 minus v4, points |
|---|---:|---:|
| 5 / 28 °C | 49 | +3.84 |
| 10 / 23 °C | 35 | +12.19 |
| 15 / 33 °C | 62 | +18.63 |

## Sensor noise and drift

This separate stress test uses the frozen saved model, training seed 42 and calibration order 0. On the unaltered main test, v5 gave 21 correct mild warnings and v4 gave 14. The two rules triggered 0 and 2 false alarms, respectively. These counts describe one specific fit. The table above averages the fresh fits.

We added synthetic independent Gaussian errors to all eight temperatures. Each level used 100 perturbations, paired across both rules. We reused identical standardized noise draws across levels, without changing model weights or thresholds. The scenarios test sensitivity and do not estimate actual instrument errors.

| Added noise, standard deviation | Healthy alarms v4 | Healthy alarms v5 | v5 trials below 1% | v5 correct mild warnings |
|---|---:|---:|---:|---:|
| Clean reference | 0.69% | 0.00% | 1/1 | 28.77% |
| 0.01 °C | 0.64% | 0.22% | 97/100 | 34.05% |
| 0.02 °C | 0.99% | **1.14%** | 35/100 | 35.23% |
| 0.05 °C | 5.58% | 8.36% | 0/100 | 39.25% |
| 0.10 °C | 26.03% | 28.78% | 0/100 | 42.60% |
| 0.20 °C | 57.25% | 58.55% | 0/100 | 43.92% |

Higher noise can push both faults and healthy readings across the threshold. An increase in correct mild warnings alone can therefore be misleading. At 0.05 °C of added noise, v5 raised false alarms more often than v4.

A separate drift test moved each temperature by ±0.10 °C across the whole set. A −0.10 °C offset on the evaporator water inlet (TEI) produced a 31.25% v5 healthy alarm rate. A +0.10 °C offset on that channel gave zero false alarms and zero correctly named warnings in 73 mild cases. Shifting all channels together by the same amount produced zero v5 false alarms in both directions. The detector is particularly sensitive to mismatched sensors.

## Missing measurements

The scorer rejected all 19 malformed input checks, covering each missing sensor, each infinite value and three reversed temperature differences. For random dropout we tested a validation wrapper that scores only physically consistent, complete rows and marks the rest unknown. A missing input never becomes a healthy decision. The wrapper does not fill values or infer a time series.

| Independent loss per temperature cell | Scorable snapshots | v5 overall fault detection | v5 correct mild warnings | v5 correct mild warnings among scorable mild cases |
|---|---:|---:|---:|---:|
| None | 100.00% | 95.81% | 28.77% | 28.77% |
| 1% | 92.29% | 88.43% | 26.55% | 28.80% |
| 5% | 66.36% | 63.60% | 18.59% | 28.34% |

Each dropout rate had 100 simulated trials. The end-to-end fault rates count unscored fault snapshots as misses. False-alarm rates in [stress.csv](stress.csv) use only scorable healthy readings. A whole missing channel would leave no scorable rows.

## Reproduce

From the repository root, run the first two commands to check the published aggregate results without the source data. To run the third command, use the bundled [frozen model](../frozen/) and provide the original, unmodified FrostByte 2019 release.

~~~powershell
python -B frostbyte/validation/test_validation.py
python -B frostbyte/validation/validate.py --paired-only
python -B frostbyte/validation/validate.py --csv "path/to/FrostByte_2019.csv"
~~~

The script verifies the exact clean counts before simulating sensor errors. Use `--output "path/to/new-folder"` to keep a separate result set. The program refuses to replace different files.

All result rates are fractions. In [paired.csv](paired.csv), `delta` is v5 minus v4, so a negative false-alarm difference favors v5. In [stress.csv](stress.csv), `guarded` names v4 and `robust` names the v5 candidate. The latter is a code identifier and does not imply proven robustness. The percentile columns describe variation across the simulated perturbations of this fixed sample.
