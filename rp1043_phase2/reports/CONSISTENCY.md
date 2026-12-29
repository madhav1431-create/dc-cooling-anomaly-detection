# Can we reduce false alarms while keeping mild fault warnings?

**The experimental filter removed some false warnings and preserved all previously detected fault windows in these comparisons.** The gain varied with the training data. Three alternative sets of healthy controls showed no reduction. Keep the original detector as the default. Treat the improved mode as a research comparison on one chiller.

## What stayed the same

Each row is a single RP-1043 experiment. Each window contains 24 consecutive samples and lasts about four minutes. Both columns below use the optional thermal trend detector. A confirmed window can remain unnamed when the classifier is uncertain.

| Recorded condition | Warnings before | Warnings after | Confirmed, both | Correct names, both | First warning, both |
|---|---:|---:|---:|---:|---:|
| 10% refrigerant undercharge | 93/211 | 93/211 (44.1%) | 91 | 69 | 8 |
| 6% condenser fouling | 51/208 | 51/208 (24.5%) | 41 | 6 | 11 |
| 12% condenser fouling | 174/209 | 174/209 (83.3%) | 160 | 116 | 9 |

We checked every window, including exact confirmation positions, across the fixed replay and 26 whole-run refits. No previously detected fault window disappeared. The filter only withholds warnings, so it cannot recover faults the trend model misses. One earlier refit still missed the entire 6% run. These measurements do not establish the onset of a leak.

## Healthy recordings

| Check | Earlier trend | Filtered trend | Warning episodes | Confirmed windows |
|---|---:|---:|---:|---:|
| Main healthy test | 0/423 | 0/423 | 0 → 0 | 0 → 0 |
| Healthy calibration | 4/422 | 4/422 | 2 → 2 | 4 → 4 |
| Reversed schedule | 11/213 | 7/213 | 4 → 4 | 4 → 0 |
| Four refits holding out charge levels | 264/2,537 (10.41%) | 240/2,537 (9.46%) | 27 → 26 | 243 → 219 |
| Four refits with fixed fault training | 87/2,537 (3.43%) | 75/2,537 (2.96%) | 21 → 17 | 67 → 58 |
| Eight other control rotations | 293/5,074 | 293/5,074 | 28 → 28 | 269 → 269 |
| Four shuffled triplets | 190/2,537 | 190/2,537 | 23 → 23 | 181 → 181 |
| Six shuffled pairs | 292/2,537 | 292/2,537 | 18 → 18 | 275 → 275 |

The reversed schedule lost four false warnings at windows 195 to 198. The separate confirmation mechanism then displayed zero false fault names, down from four. Four episodes still started. A reduction in flagged time need not reduce the number of interruptions.

The refit rows reuse the same 12 healthy experiments. The eight rotations count each control twice. Do not pool the rows. The reversed schedule was scored separately for each additional fit. Its warning totals went from 196 to 178 across eight rotations, 119 to 114 across four triplets and 168 to 152 across six pairs. The fifth pair split still flagged 340 healthy windows across its two controls and the stress run.

The charge refits saved 24 false windows. Two were extra trend warnings and 22 came from the underlying detector. For fixed-fault refits, three of the 12 removed windows were extra trend warnings. The new filter therefore applies to both types within the optional mode. The default mode remains unchanged. No refit design achieved the 1% healthy target across its control runs.

## How the check works

1. Keep the base score and [earlier thermal trend score](EARLY.md). Compare temperatures and heat flow against the learned healthy reference for similar cooling load and water temperatures. Smooth deviations using only the present and previous windows. Clear the history at run, segment, missing-row or timing breaks.
2. Check whether the temperature difference across the condenser disagrees with the operating lift and water heating, whether a suction-side change conflicts with the fouling pattern, or whether a heat imbalance appears with weak thermal evidence. The same conflict must appear twice consecutively. The two observations may include the window immediately before the first warning.
3. Preserve strong scores of at least 0.80, large flow shortfalls and above-normal condenser water heating of at least 0.5 residual scale units. Release a hold when the score rises more than 0.10 above its latest trigger. A trigger can last for the current and four following windows. No more than six original warnings can be held in one continuous episode. Once a warning is visible, only heat imbalance can interrupt it within the first two visible windows. Separate trend additions still need consistent readings.
4. Send the remaining warnings through the existing confirmation rule. Filtered windows count as clear for that step. Retain actual scores, unfiltered flags, final flags and reasons in the CSV. A withheld warning can still represent a real fault.

## Research and limitations

Paired subcooling and condenser temperature deviations informed the checks. The experimental [chiller study by Son et al., Table I and pages 395–396](https://www.ijmerr.com/2026/IJMERR-V15N4-391.pdf#page=5) reports different patterns for these two faults. We allow weak or inconsistent signs at mild severity. [Wang, Wang and Burnett](https://journals.sagepub.com/doi/10.1177/014233120102300401) use an energy balance to assess sensor reliability. We use imbalance as supporting evidence only. A [dynamic chiller study, Figure 12](https://www.mdpi.com/2079-9292/15/1/208) highlights how small flow shifts can be exaggerated by normalization. The filter avoids using such shifts to cancel alarms.

The thresholds and decisions are our exploratory rules. A one-window rule missed an undercharge window and a 6% fouling window in alternative calibration rotations. A subsequent version missed seven 6% windows with shuffled controls. Those errors informed the persistence and water-heating checks. Later refinements limited interruptions. The six pair splits were also inspected before the final timing limits were set. No comparison is an independent test of a frozen design. New machines and repeated mild experiments are needed to estimate the risk of screening out real faults.

## Reproduce the comparison

After the [previous experiments](../REPRODUCE.md), run `python -B -m early.assess` and then rebuild the replay. The evaluator checks recorded counts, original warning positions, confirmation positions and the strong-warning bypass. The charge study reuses four earlier fitted score sets. Other refits are cached locally. The filter reads no labels, experiment names as predictors, classifier scores or future measurements.

[Filter implementation](../early/consistency.py) · [Evaluation](../early/assess.py) · [Per-run table](consistency.csv) · [Filtered windows and reasons](consistency.json) · [Local CSV app](../ingest/README.md)
