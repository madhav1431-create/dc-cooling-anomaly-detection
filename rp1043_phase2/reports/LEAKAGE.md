# Can we catch a 10% refrigerant shortage more reliably?

**RP-1043 · 23 December 2026 · Decision report**

Keep the [previous detector](TARGETED.md) for research comparisons. It flagged **75 of 211** windows during the mild undercharge run and **0 of 423** healthy windows in the main test. Adding a load-dependent signal missed three more mild windows. Adding a pressure-based signal caught exactly the same mild windows and raised 17 extra healthy alarms. Neither addition warrants a dashboard change.

![Detection and healthy alarm rates for three chiller detectors](leakage.png)

## What the experiment measures

In [RP-1043](https://doi.org/10.6084/m9.figshare.28435232.v1), the lab removed 10% of the nominal refrigerant charge for one experiment. The binary detector flags abnormal operation during approximately four-minute windows. The lab log supplies the condition. This experiment cannot establish the time a leak began, how fast refrigerant escaped, or whether an alarm correctly identifies the cause. Adjacent windows share operating conditions, so 211 windows represent **one** mild experiment.

All five undercharge workbooks had already been used. The alternate run is at 40%. The extra workbook `11000.xlsx` repeats the original experiment. All 1,000 rows in its mild-charge class matched the original 10% workbook on 16 shared values at the stored precision. The new analysis therefore separates three kinds of evidence.

- **Reused comparison.** The same main windows show the effect of each proposed change.
- **Same-chiller validation.** Four complete refits hold out one severity at a time. Five previously unscored experiments test sensitivity to changed operating conditions.
- **Independent equipment.** Two public heat-pump datasets test thermal indicators. Neither contains the complete set of 23 comparable chiller inputs. External validation of the full detector is still open.

## Main result

| Measurement | Previous detector | Load-based addition | Pressure-based addition |
|---|---:|---:|---:|
| 10% undercharge | **75/211 (35.55%)** | 72/211 (34.12%) | 75/211 (35.55%) |
| First flagged window in that run | 8 | 8 | 8 |
| Healthy windows flagged | **0/423** | 7/423 (1.65%) | 17/423 (4.02%) |
| Healthy alarm groups | 0 | 3 | 3 |
| 12% condenser fouling | 163/209 | 160/209 | 163/209 |
| All six fault types combined | 1,080/1,266 | 1,072/1,266 | 1,080/1,266 |
| Binary F1 score | **92.07%** | 91.43% | 91.41% |
| Extra 6% fouling run | 38/208 | 32/208 | 39/208 |
| Alternate severe undercharge | 208/212 | 208/212 | 208/212 |
| Healthy run with reversed operating schedule | 11/213 | 12/213 | 20/213 |

The previous detector missed 136 mild windows. Misses occurred throughout the load range. In a descriptive check after testing, it caught 21 of 71 windows below 45 cooling tons, 29 of 76 between 45 and 75 tons, and 25 of 64 at or above 75 tons. The calculation uses the median of the evaporator temperature drop times evaporator water flow divided by 24. These groups help locate the misses and were excluded from model selection.

## What we tried

[Bezyan and colleagues](https://www.mdpi.com/2079-9292/15/1/208) describe the incremental charge reductions and the difficulty of interpreting small flow changes on this rig. [Kimura and colleagues](https://www.rehva.eu/rehva-journal/chapter/remote-refrigerant-leakage-detection-system-for-chillers-and-vrfs) use deviations from expected operation and consecutive readings to detect sustained changes. We adapted those ideas to the measurements available here.

**Round 1 used load and persistence.** A regression fitted to healthy training windows predicted normal temperatures and pressures at similar cooling loads and water temperatures. We tested seven signal combinations, three smoothing rates and two ways to use consecutive evidence. Eight of 42 settings passed the development checks. The [selected rule](results/rp1043-leakage/detector/locked.json) emphasized subcooling relative to suction superheat at lighter loads and condenser approach, compressor temperature rise and condenser pressure at higher loads. It smoothed the result over past and current windows, resetting at gaps. The combined cutoff was 0.493760.

**Round 2 used pressure and temperature.** After seeing the first result, we tested a second idea motivated by the external checks below. A healthy reference estimated expected temperatures from cooling load, water temperatures and condensing pressure. Of 72 settings, 33 passed the development checks. The [selected version](results/rp1043-leakage/pressure/locked.json) combined deviations in net superheat, compressor temperature rise and estimated liquid-line temperature. Additional alarms required evidence above the largest healthy calibration value. The original alarm cutoff stayed at 0.483652. That preserved all original alarms but failed to prevent additional alarms on different healthy runs.

Each round used the same training and validation assignments, kept complete experiments together, ranked on development results and saved its choice before its evaluation. Training used 4,008 windows. The 422 healthy calibration windows allowed at most four alarms. Each candidate used all four. Four development checks rotated healthy runs while holding the same five 20% fault runs aside. The average 20% undercharge recall improved from 24.76% to 48.11% and 36.32%, respectively. These repeated checks did not predict better 10% performance. The benchmark was already known and the second round followed the first evaluation. Both comparisons are exploratory.

## Holding out whole severity levels

For each row we refitted the earlier detector and load-based reference from scratch. The pressure-based addition used those identical refitted baseline scores and a new healthy regression for each fold. The chosen designs stayed fixed. The test severity was excluded from fitting and calibration, including both 40% runs together. Each fold used six healthy runs to train, three to calibrate and three to test. Other training faults were fixed. The 12 healthy test runs each appear once.

| Held-out charge reduction | Previous | Load-based | Pressure-based | Healthy flags in the same order |
|---|---:|---:|---:|---:|
| 10% | 72/211 | 71/211 | 73/211 | 0, 9, 17 of 635 |
| 20% | 58/212 | 86/212 | 83/212 | 144, 100, 144 of 634 |
| 30% | 200/209 | 200/209 | 200/209 | 29, 23, 29 of 632 |
| 40%, two runs | 410/417 | 409/417 | 410/417 | 81, 62, 81 of 636 |

Across these refits, healthy alarm rates were **10.01%**, **7.65%** and **10.68%**. The 1% calibration target did not hold across operating schedules. These are performances of separately retrained models. They differ from the fixed main result because the training and calibration experiments change. The prior use of these experiments for development also limits any claim of an unbiased performance estimate.

## Five previously unscored experiments

These 1,055 windows were disjoint from all 8,020 earlier windows. The first round was locked before reading their measurements. The second round reused them after the first result. The source log records operating deviations, so these are alarm counts on stress tests. Pooling them into the main healthy false-alarm rate would misrepresent the conditions.

| Original run | Previous | Load-based | Pressure-based | Lab note |
|---|---:|---:|---:|---|
| near normal1 | 65/212 | 67/212 | 90/212 | Some target settings missed |
| near normal2 | 13/211 | 20/211 | 26/211 | Some target settings missed |
| near normal3 | 181/210 | 173/210 | 184/210 | Poorer corrected-flow trial |
| normal cf3 | 6/211 | 5/211 | 6/211 | Flow reduced at one operating point |
| normal dpv | 211/211 | 211/211 | 211/211 | Condenser flow uncorrected |

The median condenser flow in `normal dpv` was about 229 gallons per minute, compared with about 268 in healthy training. The original detector has an explicit low-flow alarm. A response to this flow difference cannot demonstrate refrigerant loss.

**Source quality.** Two readers failed on `near normal1`. The [read-only recovery check](../leakage/legacy.py) excluded the entire first block of 31 data rows and retained 162 complete blocks. It verified the remaining columns against 430 measurements in the workbook's reduced sheet. All 5,110 eligible rows remained. Applying the same check to `near normal2` reproduced all 129,775 time, status and sensor values from the standard reader. No source workbook was edited or filled in.

## Independent equipment checks

### NIST controlled tests

The [NIST cooling-mode study and Appendix D](https://www.nist.gov/el/beed/hvacr-equipment-performance-group/fault-detection-and-diagnosis-research-data) provide fault-free and undercharged measurements at four matched operating conditions on a residential R-410A heat pump. The two preselected indicators fell in all four 10% comparisons. Median subcooling dropped 5.75°F. Subcooling minus evaporator exit superheat dropped 8.257°F. Both indicators also fell in all eight 20% and 30% comparisons.

A separate [one-indicator rule](results/rp1043-leakage/portable_lock.json) was fixed on the chiller before reading the paired NIST outcomes. It required a subcooling shortfall above 2.0744°F. On the heat pump, a matched healthy measurement supplied the reference. All four mild cases passed the cutoff. On RP-1043, the training-based reference caught only 6/211 mild windows and flagged 4/423 healthy windows. The NIST pairs reuse healthy references and cannot independently estimate false alarms.

[NIST measurements and pairing](nist_results.json) · [Fixed cutoff results](results/rp1043-leakage/portable_results.json)

### ORNL seasonal data

A separate model used [ORNL's summer baseline and 10% undercharge files](https://doi.org/10.6084/m9.figshare.32002461.v2), documented by [Yoon and colleagues](https://doi.org/10.1038/s41597-026-08853-1). It predicted liquid-line temperature from pressure and outdoor temperature on one residential heat pump. It excluded shutdowns and the first five minutes of each operating period, then used nonoverlapping four-minute windows.

The final partial baseline day had no eligible windows. The specified fallback split the baseline by elapsed time into 50% for training, 25% for calibration and 25% for testing. There were 69 training and 20 calibration windows. The detector flagged **140/141 undercharged windows** and **0/37 held-out healthy windows**. All 135 undercharged windows inside both training input ranges were flagged. The undercharged trial occurred before the baseline. This is a retrospective comparison on one machine, with short and correlated test periods.

[ORNL input checks and results by day](seasonal_results.json) · [Reproduction code](../leakage/seasonal.py)

**What remains unverified.** Neither heat pump supports an end-to-end test of the saved 23-channel chiller detector. A [separate laboratory marine chiller study](https://www.mdpi.com/1099-4300/28/8/840) describes an independent rig, but I could not verify a downloadable matching raw series. A new validation needs a second compatible chiller with repeated healthy and 5–10% undercharge trials across matched loads. Keep those trials separate from calibration and record the true onset if lead time matters. For the existing model, prioritize reducing false alarms when healthy operating conditions change before increasing sensitivity again.

## Testing a second chiller

The [external evaluator](../leakage/external_chiller.py) runs all three saved models at their locked cutoffs. It rejects measurements duplicated across runs or copied from the prior window sets. This catches renamed recordings and simple shifts of window boundaries. It cannot establish independent provenance by itself. Verify the equipment log, reference units and measurement definitions before interpreting a new result.

Run `python -B -m leakage.external_chiller recordings.npz` in the training environment. It prints the comparison as JSON without changing the models. Each input archive represents one separate machine. Use numeric arrays and Unicode strings with no pickled objects.

| Array | Required content |
|---|---|
| `equipment_id`, `units`, `columns` | Unique scalar equipment ID, scalar string `RP-1043` confirming unit conversion, and the exact 23 [channel names in order](results/rp1043-leakage/detector/locked.json) |
| `x` | One row per reading with the 23 measurements in the original units and conventions |
| `run`, `time_s`, `status` | One experiment name, elapsed time in seconds and operating status per row. Use contiguous runs, nominal ten-second spacing and status 20 for equivalent operation |
| `undercharge_pct` | One experimental label per row, constant within each run. Include a healthy run at 0 and a separate 5 or 10 percent undercharge run |

## Verification and reproduction

[First evaluation](results/rp1043-leakage/detector/evaluation/results.json) · [Second evaluation](results/rp1043-leakage/pressure/evaluation/results.json) · [Validation checks](../leakage/check.py) · [Previous model](TARGETED.md)

The read-only checks reproduced the fixed and challenge predictions, independently recounted 32 score files, checked run and severity separation, and compared shortened inputs to full sequences. The 18 existing tests and six external input tests passed. Replaying the downloaded external inputs reproduced the two reports. Run the following in the [project training environment](../README.md) to verify existing files. The two external checks require internet access.

```powershell
python -B -m leakage.check
python -B -m unittest -q
python -B -m leakage.external_nist
python -B -m leakage.seasonal
```

For a fresh study, use a separate copy containing the original archive, prepared inputs, and all models through the preceding [charge follow-up](TARGETED.md). The new experiment directory and both external JSON reports must be absent in that copy. Keep the order below so the portable cutoff is saved before loading NIST outcomes. Matplotlib is required only for the chart.

```powershell
python -B -m leakage.portable freeze
python -B -m leakage.external_nist
python -B -m leakage.portable evaluate
python -B -m leakage.seasonal
python -B -m leakage.develop
python -B -m leakage.validate
python -B -m leakage.pressure
python -B -m leakage.evaluate_pressure
python -B -m leakage.check
python -B -m leakage.plot
```
