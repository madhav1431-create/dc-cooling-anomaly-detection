# Low refrigerant charge and condenser fouling

**RP-1043 follow-up · 22 December 2026 · Exploratory comparison**

The new detector caught **119 more windows with condenser fouling** and **six more with low refrigerant charge** than the [previous Extra Trees model](IMPROVEMENT.md). These are net gains on the same lab runs. Low charge remains difficult. The new detector missed 136 of 211 windows and raised its first alarm later in the run.

![Previous and follow-up detection rates on three fault runs with healthy alarm counts](targeted.png)

## What the alarms mean

A window contains 24 readings, usually about four minutes. Each one inherits the condition of the lab run. The model raises a general fault alarm. We know which fault was present from the experiment log. A 78% result for fouling means the alarm was active in 78% of that run's windows. It gives no estimate of how many independent fouling incidents would be identified or how accurately their cause would be diagnosed.

There is **one lab run per mild fault** on one chiller. Adjacent windows are related. Earlier results informed the choice of faults, and the first pass below prompted a second experiment on the same benchmark. Both rounds used only development data for fitting, ranking and calibration. Neither provides a fresh estimate of generalization.

## Main comparison

| Fault in the main test | Previous | First pass | Follow-up | Net change from previous |
|---|---:|---:|---:|---:|
| Low charge, 10% | 69/211 (32.70%) | 56/211 | **75/211 (35.55%)** | +6 |
| Condenser fouling, 12% | 44/209 (21.05%) | 163/209 | **163/209 (77.99%)** | +119 |
| Overcharge | 194/212 | 208/212 | 212/212 | +18 |
| Reduced condenser flow | 208/212 | 212/212 | 212/212 | +4 |
| Reduced evaporator flow | 204/208 | 208/208 | 208/208 | +4 |
| Non-condensable gas | 211/214 | 210/214 | 210/214 | −1 |
| **All fault windows flagged** | **930/1,266** | **1,057/1,266** | **1,080/1,266** | **+150** |
| Healthy windows flagged | 0/423 | 0/423 | 0/423 | 0 |
| Equal-weight mean recall for the two target faults | 26.88% | 52.27% | 56.77% | +29.89 points |
| Equal-weight mean recall across six faults | 73.34% | 83.46% | 85.28% | +11.94 points |
| Binary F1 score | 84.70% | 91.00% | 92.07% | +7.37 points |

The follow-up caught 238 of 420 target windows, up from 113. For low charge it added 12 previously missed windows and lost six. For fouling it added 120 and lost one. The first low-charge alarm moved from the first retained window to the eighth. For 12% fouling both detectors first flagged window nine. The experiment labels do not establish fault onset times, so these positions cannot measure warning lead time.

## What happened on other runs?

| Separate experiment | Previous | First pass | Follow-up |
|---|---:|---:|---:|
| Milder fouling, 6% | 1/208 (0.48%) | 38/208 | **38/208 (18.27%)** |
| Severe low charge, changing load | 189/212 | 208/212 | 208/212 |
| Healthy, reversed operating schedule | 10/213 (4.69%) | 11/213 | **11/213 (5.16%)** |
| Consecutive groups of false alarms on that healthy run | 3 | 4 | 4 |

The separate 6% fouling run still had 170 missed windows. The 1% false-alarm target was met on the healthy calibration windows and exceeded on the reversed schedule. This matters for a dashboard that would monitor a chiller across different operating conditions.

## How the detector works

1. **Compare similar operating conditions.** The model uses the 18 previous channels plus four onboard water temperatures and compressor current. It estimates healthy readings from outlet chilled-water temperature, inlet condenser-water temperature and cooling load. A cubic regression captures the broad trend. The 32 closest healthy training windows refine the expected value and spread. This combines ideas from [Radhakrishnan and colleagues' HVAC regression study](https://www.merl.com/publications/docs/TR2006-094.pdf). All healthy reference fits use only the training portion of each split.
2. **Measure heat transfer and refrigerant behaviour.** [Nguyen and colleagues, sections 4.2–4.3](https://link.springer.com/article/10.1007/s44189-026-00114-5) describe how subcooling effectiveness can fall in both faults while the condenser's log-mean temperature difference moves in opposite directions. The model considers these signals alongside heat-transfer estimates, pressure, compressor temperature rise and power per ton. [Research on virtual refrigerant charge sensing](https://www.sciencedirect.com/science/article/abs/pii/S0140700714002540) motivated combining superheat and subcooling. This implementation estimates an alarm score, not refrigerant mass.
3. **Handle changing loads.** Following the concern about operating changes in [Bezyan and colleagues' dynamic chiller study](https://www.mdpi.com/2079-9292/15/1/208), the model reduces the influence of rapidly changing readings. It keeps every eligible evaluation window. A paired lab temperature replaces an onboard reading if they differ by more than 4°F. Invalid log means are excluded from the median. A variable with fewer than 12 valid readings contributes zero standardized deviation.
4. **Combine evidence.** The first pass uses 40% from a smoothed nine-channel tree model, 30% from a general tree model using the expanded measurements and 30% from the stronger of two specialist tree scores. A separate flow check raises the score for drops between 3% and 6% below the healthy median. It saturates at 6%. One threshold applies to the resulting score.
5. **Recover some low-charge coverage.** The follow-up smooths the previous detector's score with 25% weight on the current value and 75% on the prior average, starting at zero after each break. The final score is the larger of the first-pass score and 0.78 times that average. The selected rule uses no extra charge-only classifier. It uses current and past measurements, with run, segment and position used only to reset history.

These combinations, weights and thresholds are project choices. The papers motivated the measurements. The reported results come from this project's own [RP-1043 data](https://doi.org/10.6084/m9.figshare.28435232.v1).

## How the models were selected

The [original partition](../protocol.json) kept entire experiments together. Training used 4,008 windows, including 1,692 healthy ones. Four internal checks held back the same five 20% fault runs and rotated separate healthy run pairs for calibration and evaluation. These rotations probe sensitivity to the choice of healthy runs. They reuse the same fault runs. Final validation used 1,690 windows, with 422 healthy windows for threshold calibration. The strict rule `score > fifth-largest healthy score` allowed at most four validation false alarms. Each model in the comparison used four.

- **First pass.** Two of 39 settings passed the development criteria. These limited average healthy alarms to 2% and each rotation to 4%, required at least 95% detection for both water-flow faults and guarded overcharge and gas detection. Ranking rewarded the weaker of the two target recalls. The [saved choices](results/rp1043-targeted-v3/locked.json) preceded extraction of the expanded test channels. The selected setting was `combined/complement:0.12`. The other eligible setting flagged 6 low-charge and 38 fouling windows. The nine-channel control with a flow check flagged 40 and 68. The [full comparison](results/rp1043-targeted-v3/comparison.json) includes these outcomes and the original LSTM.
- **Exploratory follow-up.** The first pass lost 13 low-charge windows compared with the previous model, motivating a new round. Of 24 combinations, 14 met the [additional criteria](../targeted/charge.py). Two tied on the development ranking. The first in the predefined order, `corroborate:0.25`, was [locked](results/rp1043-charge-followup/locked.json) before replay. Its strict cutoff was `0.48365208598298726`. Development recall for low charge varied from 24.8% on the repeated 20% checks to 96.7% on the 30% validation run. This variation supports testing on more runs before deployment.

## Use and verify the saved model

[Online detector](../targeted/detector.py) · [Column order](../targeted/channels.py) · [Saved numerical results](results/rp1043-charge-followup/results.json) · Model bundle (generated locally)

Use the local Python 3.12 training environment from the [project README](../README.md). The fitted models used Python 3.12.10, NumPy 2.5.4, scikit-learn 1.9.1 and joblib 1.6.0. Keep the project code, local experiment files and their manifests together. Load only trusted model files. The following commands check the completed experiments without training.

```powershell
python -B -m targeted.check
python -B -m targeted.check_stream
python -B -m unittest -q
```

**Verification passed.** The first check verified run separation, file checksums, thresholds and all 24 score files from six detectors. It reconstructed the selected rule from both component scores and reproduced 4,012 decisions without labels. Truncating a sequence or replaying individual runs preserved earlier scores. The streaming detector matched all 2,322 main, extra and stress decisions one window at a time. Gap handling, rejection of invalid inputs and the 18 existing tests also passed.

For a real-time replay, create one `targeted.detector.Detector()` per chiller. Apply the original status-20 and eligibility rules first. Pass `update(readings, times, run, first_row, segment)` a 24 by 23 array in `FIELDS` order, 24 clock readings in seconds and the source identifiers. It returns the score and a Boolean alarm. Keep the same instance across consecutive windows. Reset it after a shutdown. A new run, changed segment, row gap or clock gap resets history automatically.

### Reproduce training in a fresh copy

Start with the existing [baseline](RESULTS.md) and [previous model](IMPROVEMENT.md), their prepared inputs and the original archive. The new experiment folders and `prepared_targeted` should be absent in the fresh copy. Existing completed runs are protected from replacement.

```powershell
python -B -m targeted.channels develop
python -B -m targeted.learn
python -B -m targeted.combined
python -B -m targeted.freeze
python -B -m targeted.channels test
python -B -m targeted.score
python -B -m targeted.charge
python -B -m targeted.confirm
python -B -m targeted.check
python -B -m targeted.check_stream
```

Regenerate the figure with `python -B -m targeted.plot` in an environment with Matplotlib.

**Next research step.** Keep this candidate separate from the dashboard. Test the frozen model on independent mild low-charge and fouling runs at matched loads and on additional healthy schedules. Record first alarms relative to known fault onset, missed intervals and false-alarm groups per healthy hour. If possible, replicate on a second chiller before making a deployment claim.
