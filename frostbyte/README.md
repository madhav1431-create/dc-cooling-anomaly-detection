# FrostByte · Chiller fault detection across machines

A model trained only on RP-1043 raised alarms on 993 of 1,000 healthy readings from a second machine. The **FrostByte** mode uses an adapted model for individual steady-state snapshots. It runs locally from the numerical model files in this directory. RP-1043 remains the default in the [Streamlit app](../rp1043_phase2/ingest/README.md).

[Research manuscript](paper/README.md) · [Stress tests and statistical checks](validation/README.md) · [Reproduce the studies](REPRODUCE.md) · [Model files](frozen/README.md)

## Try the dashboard

Use Python 3.12 in a fresh virtual environment. From the repository root on Windows, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r frostbyte/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run rp1043_phase2/ingest/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

1. Select **FrostByte**. The **Research comparison** tab works immediately.
2. In **Analyze CSV**, select **Download synthetic example** and upload [example_synthetic.csv](example_synthetic.csv) and choose **Analyze snapshots**. These seven invented inputs demonstrate the controls. They are unsuitable for measuring accuracy.
3. Switch from **Guarded v4** to **Improved v5**. In this example v5 adds a warning at CSV row 4 and withholds one at row 5. Select the changed-rows filter to see why. The CSV download contains the three decisions.
4. A **review** is a possible diagnosis with insufficient evidence for an alarm. A **warning** means the chosen rule passed. Every row stands alone, so there is no time-based confirmation. The RP-1043 recording workflow uses different inputs and retains its own confirmation step.

The eight required columns are entering and leaving evaporator water (`TEI`, `TEO`), entering and leaving condenser water (`TCI`, `TCO`), evaporating and condensing refrigerant temperatures (`TRE`, `TRC`), and suction and discharge temperatures (`T_suc`, `TR_dis`). Use matching measurements in °C. CSV files must be UTF-8, up to 10 MiB and 25,000 snapshots. Missing, repeated or invalid temperature columns cause rejection of the upload. Extra columns, including fault labels, are ignored.

| Code | Proposed condition |
|---|---|
| normal | No fault proposed |
| fwc | Reduced condenser water flow |
| fwe | Reduced evaporator water flow |
| rl | Refrigerant leak |
| nc | Non-condensable gases |

**Reduced flow and condenser fouling are different faults.** FrostByte has no fouling or refrigerant overcharge class. Use this model for research only.

## Results side by side

### What changed with the warning rule?

**Guarded v4** applies a higher warning threshold to reduced condenser flow. **Sensitive v4** uses one shared cutoff. **Improved v5** checks the water temperature rise and refrigerant temperature span together when the proposed fault is reduced condenser flow. It retains strong guarded flow alerts and leaves all other guarded decisions intact. The proposed diagnosis is identical across all three choices.

| Primary evaluation | Guarded v4 | Sensitive v4 | Improved v5 |
|---|---:|---:|---:|
| Correct mild warnings, original draws | 20.25% | 31.73% | 34.89% |
| Healthy alarms, original draws | 0.44% | 1.14% | 0.00% |
| All faults detected, original draws | 95.42% | 96.08% | 96.25% |
| **Correct mild warnings, repeat draws** | **20.34%** | **32.40%** | **32.47%** |
| Healthy alarms, repeat draws | 0.41% | 1.15% | 0.00% |
| All faults detected, repeat draws | 95.41% | 96.11% | 96.12% |

The [original draws](results/followup_comparison.csv) used 10 training seeds and 10 calibration orders. The [repeat draws](results/fresh_comparison.csv) used 12 different seeds and 5 orders. Both reused the same main evaluation set of 288 healthy and 1,336 faulty snapshots, including 73 mild condenser flow examples. Correct mild warnings require both the fault name and an alarm. The v5 gain over guarded v4 was **12.12 percentage points** on the repeat draws, calculated before rounding. The [95% bootstrap interval](validation/README.md) of 7.65–16.55 points concerns variability across training samples on these particular readings.

The [single frozen example](results/saved_run.csv) uses seed 42 and order 0. It improved from 14 to 21 correct mild warnings out of 73, with nine gains and two losses. False alarms fell from two to zero out of 288 healthy examples. This single run and the averages answer different questions.

### Do the gains hold across inlet temperatures?

| Repeat split | v4 correct mild | v5 correct mild | v4 healthy alarms | v5 healthy alarms |
|---|---:|---:|---:|---:|
| Main | 20.34% | 32.47% | 0.41% | 0.00% |
| Rotating inlet pairs | 14.39% | 27.05% | 0.19% | 0.00% |
| Rotating evaporator bands | 15.17% | 28.35% | 0.17% | 0.08% |
| Rotating condenser bands | 15.66% | 30.03% | 0.23% | 0.03% |

All 255 pooled v5 evaluations stayed below 1% healthy alarms. Within individual inlet pairs, eight of 1,335 evaluations exceeded 1%, reaching 1.56%. At 0.02 °C simulated independent sensor noise, the saved v5 averaged **1.14%** healthy alarms, increasing to **8.36%** at 0.05 °C. The clean results cannot guarantee field performance. Most mild cases remain undetected. [Original conditions](results/followup_conditions.csv) · [Repeat conditions](results/fresh_conditions.csv) · [Noise, bias and missing data](validation/README.md)

### Which training approach worked best?

The table reports five-class macro F1, giving each condition equal weight. It measures proposed diagnoses before warning thresholds. The 200-label columns use one fit, while the 50-label column averages ten fits. Compare the two 200-label columns to isolate the effect of adding capacity channels.

| Training method | 200 labels, capacities included | 200 labels, temperatures only | 50 labels, temperatures only |
|---|---:|---:|---:|
| Local trees | 99.93% | 91.91% | 90.00% |
| Pooled trees | 99.71% | 94.04% | **92.79%** |
| Local neural network | 100.00% | 94.04% | 91.20% |
| Fine-tuned neural network | 99.54% | 93.36% | 90.93% |

Capacity measurements can expose the deliberately imposed flow changes. The temperature-only detector uses pooled trees trained on 3,166 RP-1043 snapshots and 50 FrostByte labels, ten per class. Ten more healthy readings support calibration. The per-fit budget excludes earlier development and model selection. FrostByte provided an external test for the initial source-only model. The adapted versions have been developed on this same dataset and still need [independent testing on a new machine or fresh experimental runs](validation/NEXT_STUDY.md).

## Study archive

| Study | Evidence | Reproduction code |
|---|---|---|
| v1 · Source-only transfer | [Internal and external results](results/v1_transfer.json) | [Transfer](transfer.py) |
| v2 · Adaptation and capacity channels | [12 methods](results/v2_comparison.csv) | [Transfer](transfer.py) |
| v3 · Fewer labels | [Learning curves](results/v3_learning_curves.csv), [matched comparisons](results/v3_paired_comparisons.csv), [warning cutoffs](results/v3_cutoff_comparison.csv) | [Transfer](transfer.py) |
| v4 · Healthy reference and alarm limits | [Calibration](results/v4_comparison.csv), [adaptive](results/v4_adaptive_comparison.csv), [guarded](results/v4_guarded_comparison.csv) | [Calibration study](warnings_study.py) |
| v5 · Mild reduced flow | [Rule comparison](results/v5_comparison.csv), [original draws](results/followup_draws.csv), [repeat draws](results/fresh_draws.csv) | [Rule study](warnings_study.py), [rebuild and repeats](train.py) |

In the CSVs, `robust` identifies Improved v5. It is an experiment name. Rates are fractions. More detail appears in the [manuscript](paper/README.md).

## Data credits

- Ron van de Sand and Jörg Reiff-Stephan, TH Wildau, [FrostByte](https://doi.org/10.15771/1894), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This noncommercial study mapped labels, calculated temperature features and flow proxies, fitted models and summarized outcomes.
- Zengrui Tian, [Chiller operation data set, ASHRAE RP-1043, version 1](https://doi.org/10.6084/m9.figshare.28435232.v1). We converted temperatures to Celsius and reduced each eligible source window to one reading.

Raw data, training caches and private serialized models are excluded. Obtain the original datasets from their publishers to repeat training.
