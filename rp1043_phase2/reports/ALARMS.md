# Reducing false alarms as chiller conditions change

**RP-1043 · 26 December 2026 · Research decision**

Keep the [existing detector](TARGETED.md) and show its warning immediately. If the dashboard needs fewer interruptions, test a second status called **confirmed** alongside the original warning. Leave the original warning visible while waiting. The project’s saved detector, alarm cutoff and dashboard are unchanged.

The strongest filter reduced false flags during measured changes from **118 to 69 in 1,054 healthy windows**. It also missed eight more mild undercharge windows and 18 more fouling windows on the main test. No alternative met the 1% false-alarm target across the 12 healthy experiments.

![False alarms and fault detections for six notification rules](alarms.png)

## What changed during operation

A window contains 24 readings taken roughly ten seconds apart. An episode is a continuous series of flagged windows. An hour-long alarm counts as one episode, so we report both episode counts and time spent flagged.

The healthy run with a reversed schedule had **four episodes**. Two began during measured changes. The other two began after gaps of 210 and 130 seconds. Comparing temperatures across those gaps would incorrectly treat the readings as continuous. A gap tells us that recent history is missing. It does not establish that a load change occurred.

The original detector also raised a long alarm on a healthy run in a separate refit. One episode lasted **105 consecutive windows**, about seven hours. Waiting for two more readings of the model score can filter brief interruptions but leaves most of that episode intact.

## All methods on the same comparisons

These are two different evaluations of [the same laboratory chiller](https://doi.org/10.6084/m9.figshare.28435232.v1). The 12 healthy runs in the first table appear exactly once each as held-out controls across four refits. Each refit excludes an entire undercharge severity from fitting and calibration. Three healthy runs calibrate the original cutoff in each refit. Each refit has its own fitted detector. Windows next to one another are correlated.

| Notification rule | Healthy flags / 2,537 | False episodes | During changes / 1,054 | Undercharge detected / 1,049 |
|---|---:|---:|---:|---:|
| Original warnings | 254 (10.01%) | 25 | 118 | 740 |
| Wait during changes | 241 (9.50%) | 24 | 107 | 725 |
| Wait after gaps too | 235 (9.26%) | 23 | 105 | 723 |
| Require stronger evidence | **157 (6.19%)** | 8 | **69** | 719 |
| Model vote | 214 (8.44%) | **5** | 92 | 738 |
| Vote and wait | 210 (8.28%) | **5** | 89 | 725 |

Of the 2,537 healthy windows, 1,054 were tagged as changing, 13 began a segment without showing an internal change and 1,470 were other windows. The stronger rule reduced false flags in these groups from 118 to 69, 3 to 0 and 133 to 88 respectively. Its overall reduction was **38.2% relative**, or 3.82 percentage points. Undercharge detection fell from 70.54% to 68.54%.

A single healthy run, `normal r`, still accounted for 103 of the 157 remaining flags. Voting recorded 202 flags on this run, compared with 144 originally. The five episodes under voting conceal substantial time spent in alarm.

| Undercharge severity held out | Healthy flags, original → stronger | Undercharge detected, original → stronger |
|---|---:|---:|
| 10% | 0 → 0 of 635 | 72 → 68 of 211 |
| 20% | 144 → 103 of 634 | 58 → 54 of 212 |
| 30% | 29 → 11 of 632 | 200 → 196 of 209 |
| 40%, two runs | 81 → 43 of 636 | 410 → 401 of 417 |

### Main test and reversed schedule

The following comparison uses the previously saved main detector as its baseline. All methods flagged **0 of 423** healthy main-test windows. The reversed schedule is a separate stress test. The two evaluations reuse some experiments and must be reported separately.

| Rule | Reversed flags / 213 | Reversed episodes | 10% undercharge / 211 | 12% fouling / 209 | All main fault windows / 1,266 |
|---|---:|---:|---:|---:|---:|
| Original warnings | 11 | 4 | 75 | 163 | 1,080 |
| Wait during changes | 7 | 2 | 75 | 154 | 1,067 |
| Wait after gaps too | **4** | **1** | **75** | 145 | 1,058 |
| Require stronger evidence | 5 | 1 | 67 | 145 | 1,050 |
| Model vote | 8 | 2 | 62 | 146 | 1,039 |
| Vote and wait | 4 | 1 | 62 | 128 | 1,015 |

**Delay matters.** Waiting after gaps retained the first mild undercharge warning at window 8 and the first fouling warning at window 9. It reduced overall main-test recall from 85.31% to 83.57%. It also caught only 30 of 208 windows in the separate 6% fouling run, down from 38. A short warning can disappear entirely. In the grouped 20% run, the first notification moved from window 34 to 155 because the early episode ended before confirmation. Window numbers measure position in the recording. The actual onset of a leak was never observed.

The five [other challenge runs](LEAKAGE.md) have ambiguous labels. For example, `near normal3` went from 181 to 170 flagged windows under the stronger rule, with a remaining 108-window episode. The uncorrected flow experiment still flagged all 211 windows. These counts are excluded from healthy false-alarm estimates.

## How the rules work

[ASHRAE Guideline 36, Addendum x, pp. 69–70](https://www.ashrae.org/file%20library/technical%20resources/standards%20and%20guidelines/standards%20addenda/g36_2018_x_20210709.pdf#page=69) discusses adjusting alarm delay for noisy signals and missed faults. A [field study of chiller diagnostics](https://www.sciencedirect.com/science/article/abs/pii/S0378778814000243) screened transients and discussed the trade-off between false alarms and missed faults. The numerical settings below are project experiments. They are not equipment protection settings.

1. **Immediate warning.** Keep the original strict cutoff. It is 0.483652 for the main detector. A high original score of at least 0.80 or an existing direct low-flow alarm bypasses the wait. Clear state at a run change, a segment boundary, a row gap, invalid input or a sample interval outside 5–15 seconds.
2. **Wait during changes.** Mark a change when the standard deviation within a window or the absolute difference between consecutive means exceeds 0.8°F for evaporator leaving temperature, 0.8°F for condenser entering temperature or 3 refrigeration tons for load. Load uses the evaporator water temperature drop multiplied by its flow in gpm and divided by 24. For warnings beginning during a change, require three consecutive positive windows. Other warnings remain immediate. Never backfill a notification.
3. **Wait after gaps too.** Apply the same three-window rule to the first complete window after every reset, including the beginning of a run. If a warning persists it generally adds about eight minutes to the first warning. A broken sequence begins again.
4. **Require stronger evidence.** Require three hits for changing starts or two for other starts, with at least one score above the largest healthy calibration score in the current warning sequence. The main calibration maximum was 0.505986. This rule can suppress weak warnings indefinitely. It is sensitive to extreme calibration values.
5. **Model vote.** Rotate the healthy calibration runs and retrain on the remaining eligible runs. Use a majority of five models in the main comparison and three in each grouped comparison. Each member has a separate 1% calibration budget. No member fits or calibrates on that comparison’s evaluation runs. The original strong and low-flow warnings take priority. The last variant also waits at transitions and restarts.

No future readings, operating labels or experiment names determine a predicted fault. Run identifiers enforce boundaries. Existing experiments had been examined before this work. The gap and voting variants followed the first comparison. These results are exploratory and do not establish performance on new hardware.

## Second chiller search

**A real second machine was checked.** The [NIST IBAL thermal storage recordings](https://www.nist.gov/el/beed/intelligent-buildings-agents-project/data/sample-experimental-thermal-storage-data) contain two days of ice charging on water-cooled Chiller 2. The project verified the files and units and read 6,664 records. Of 6,600 powered observations, 274 complete four-minute windows were available. The remaining 24 observations were split across incomplete tails on different days.

Only the evaporator outlet temperature part of the change check transferred directly. It tagged **18 of 128** windows on October 20 and **3 of 146** on October 25, 2017. Both initial windows showed a change. The remaining windows contributed 19 of 272. These are temperature changes. The experiment provides no confirmed normal-versus-fault labels or complete refrigerant measurements. Its glycol loop also differs from the RP-1043 water loop. No chiller fault rate, accuracy or leak detection result can be inferred from those 21 tags.

| Alternative | Compatibility decision |
|---|---|
| [Feng et al., marine screw chiller, section 2.3 and Table 3](https://www.mdpi.com/1099-4300/28/8/840) | Strongest labeled lead. The separate rig has 10-second sampling, healthy operation and a 10% refrigerant shortage. Its 24 listed signals omit several direct matches, including real electrical power, condenser water flow and the second set of four water temperatures. The paper describes steady-state screening. No downloadable raw recordings were verified. Request the independent target rig only. |
| [Two-unit chiller dataset](https://www.kaggle.com/datasets/trevoragankarch/chiller-data-set) | 336 hourly rows across two units. Missing refrigerant pressures, subcooling and confirmed undercharge levels. |
| [Berkeley Lab simulated chiller plant](https://faultdetection.lbl.gov/dataset/simulated-chiller-plant/) | Useful for a separate plant simulation study. It cannot demonstrate transfer to measured 10% undercharge on another physical chiller. |

**Independent validation is still open.** The next step is to request the marine rig’s raw test logs from the authors. Verify the machine, units, timing, operating states and sensor meanings against the [input requirements](LEAKAGE.md#testing-a-second-chiller). If only a subset matches, freeze a reduced model trained on the same subset of RP-1043 before inspecting external outcomes. Report that as a separate model. Reserve independent healthy trials with ramps and restarts and multiple mild undercharge trials for testing. Avoid silently filling absent channels or tuning against those trials.

## Reproduction and checks

[Counts and denominators](alarms.json) · [NIST sources, checksums and results](ibal_results.json) · [Detailed replay](results/rp1043-alarms/results.json) · [Voting results](results/rp1043-alarms/rotation/results.json) · [Per-run audit](results/rp1043-alarms/rotation/audit.json)

The [streaming rules](../alarms/policy.py) and [gap handling](../alarms/notifications.py) are optional. For a research replay, create one `GapDetector` per chiller using the corresponding healthy calibration maximum. Keep `original.warning` available next to `gap_confirmed`. Continue to validate that the machine is running before sending complete windows.

Use the project training environment and the existing [targeted](TARGETED.md) and [undercharge](LEAKAGE.md) results. The replay verifies the original artifact checksums. The rotation study trains 12 additional comparison models and stores their scores. It leaves the original models in place. The NIST check downloads two public files into memory. The figure requires Matplotlib.

```powershell
python -B -m alarms.compare
python -B -m alarms.robustness
python -B -m alarms.audit
python -B -m alarms.check_stream
python -B -m alarms.ibal
python -B -m alarms.figure
python -B -m unittest -q
```

A separate metric implementation verified the labeled evaluations. The audit checked 6,963 window decisions across the main, extra, stress, unlabeled and grouped comparisons, including reused runs. An online check reproduced the model scores and decisions on all 425 stress windows and the first 12 windows from each of eight main test runs. These verification counts are not counts of independent measurements.
