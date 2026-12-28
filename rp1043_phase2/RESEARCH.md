# Detecting mild faults on the RP-1043 chiller

**Experiment design · 22 December 2026 · rp1043-mild-v1**

The primary comparison asks how much detection improves when a binary LSTM learns from labelled faults in addition to healthy operation. Its comparator is an LSTM autoencoder trained on healthy sequences. The primary estimate is the supervised model's six-family mean recall minus the autoencoder's six-family mean recall, in percentage points. Report the actual healthy test false-positive rate and false-alarm bursts per hour beside each value.

The operating condition is assigned at the workbook level. Each mild fault appears in only one test run on one laboratory machine. This is an experiment about detecting existing mild faults. It does not measure advance warning, fault onset, failure prediction or readiness for deployment in a data centre.

## Research decisions

| Evidence | Decision for this study |
|---|---|
| [Jin et al., 2019, Figures 6–8](https://arxiv.org/pdf/1902.06366#page=4) tested faults milder than the severe examples seen during training. Their diagnostic task allowed uncertainty about which fault was present. | Hold the mild conditions out by run. Evaluate a binary alarm for each fault family. A list of possible diagnoses has a different success criterion. |
| [Kim and Kim, 2021, Tables 2–4](https://www.mdpi.com/1996-1073/14/7/1945) studied several classifiers with varied severity coverage and randomly divided 11,691 observations 70/30. | Include Random Forest. Keep neighbouring rows from an experiment together. Use the 12% fouling run for the main comparison and reserve the milder 6% run for a separate challenge. |
| [Guo et al., 2025, dataset description and Table 1](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0320563) selected 11,000 observations spanning normal operation and seven mild conditions for a 7:3 split. | Start from the [original run workbooks in the Figshare release](https://doi.org/10.6084/m9.figshare.28435232.v1). Preserve run identity and avoid combining derived tables with the same raw readings. |
| [Beghi et al., 2014, sections 5–6](https://skoge.folk.ntnu.no/prost/proceedings/ifac2014/media/files/2382.pdf#page=4) divided healthy observations into development and validation groups for one-class detection. Their analysis also considered how faults affected feature selection. | Choose the healthy-only model settings in advance. Healthy runs alone supply its scaling, fitting and calibration data. Keep operating-state screening distinct from steady-state filtering. |
| [Bezyan et al., 2026, Figure 12 and Tables 4–5](https://www.mdpi.com/2079-9292/15/1/208) found a flow difference of 1.4 gpm in a leakage analysis, within a reported ±2.2 gpm measurement uncertainty. They showed how scaling can magnify small offsets. | Run the same windows with and without the flow sensors. The [training profile](DATA_CHECKS.md) also finds very large direct changes in the deliberately reduced-flow runs. |
| [Arjunan et al., 2022, sections 2–4](https://www.samy101.com/assets/pdf/2022-buildsys-fdd-1dcnn.pdf#page=3) used a causal temporal convolution model and applied five-fold validation separately to each severity subset. | Retain sequences for the LSTMs. Test transfer to unseen severity levels. Avoid ranking models against published scores from different splits. |
| [Mulumba and Sousa, 2025, sections 2–3](https://s3.us-east-1.amazonaws.com/climate-change-ai/papers/neurips2025/28/paper.pdf#page=3) used repeated temporal splits and accounted for serial dependence in chiller readings. | Show per-run results. Avoid confidence intervals that assume independent windows. Each workbook has its own time origin, so a chronological split across concatenated workbooks would be misleading. |
| [Malhotra et al., 2016](https://arxiv.org/abs/1607.00148) used reconstruction error after learning normal behaviour with an LSTM encoder and decoder on other sensor datasets. | Use a healthy-only reconstruction model as a comparator. The 24-step window and mean squared error here are project choices. |
| [Xu et al., Energy and Buildings](https://www.sciencedirect.com/science/article/pii/S0378778825011788) investigated physics-informed autoencoders for chiller sensor bias. | Keep sensor corruption distinct from the imposed equipment conditions. A later experiment could assess robustness to meter bias separately. |
| [Ship chiller domain adaptation study, section 4](https://www.mdpi.com/1099-4300/28/8/840) paired RP-1043 with a second laboratory chiller. | Evidence for transfer to another machine would require a second source of equipment data. M100's computer-health labels are unsuitable as a direct substitute. |

These sources motivate the comparison. They do not establish novelty or give an expected accuracy for this split.

## Fixed experiments

[The protocol](protocol.json) assigns whole workbooks before creating windows. The numerical suffixes below identify files. Physical severity units vary by family.

| Condition | Training codes | Validation code | Main test code |
|---|---|---|---|
| Condenser water flow reduction, FWC | 20, 40 | 30 | 10 |
| Evaporator water flow reduction, FWE | 20, 40 | 30 | 10 |
| Low refrigerant charge, RL | 20, 40 | 30 | 10 |
| Refrigerant overcharge, RO | 20, 40 | 30 | 10 |
| Condenser fouling, CF | 20, 45 | 30 | 12 |
| Non-condensable gas, NC | 3 | 2 | 1 |
| Healthy controls | 8 runs | 2 runs | 2 runs |

The log flags missed operating conditions in `nc5`. The `cf6` challenge has 208 fault windows only. It contributes neither to the main six-family mean nor to the estimate of false alarms. The log also identifies a pump difference for `fwc30` and `fwc40`. Repeat the supervised comparison omitting both of these runs while retaining the same healthy controls and test data. Healthy-only training already excludes them. This sensitivity check reduces the training data too, so it cannot isolate the pump's causal effect.

**Inputs.** Core channels are entering and leaving evaporator and condenser water temperatures, two refrigerant pressures and power. The extended version includes both water flows. Require the same complete nine-channel rows even for the core comparison. Calculate each channel's mean and population standard deviation from the 40,608 healthy training readings. Reuse those numbers unchanged. The detector never receives the run name, time, row, status, experimental condition, severity or fault indicator as a predictor.

| Detector | Training examples | Representation and score |
|---|---:|---|
| LSTM autoencoder | 1,692 healthy | Reconstruct each sequence and average squared error over all time steps and channels |
| Binary LSTM | 4,008 labelled | Estimate fault probability from the full sequence |
| Isolation Forest | 1,692 healthy | Use each channel's mean and population standard deviation, then negate the raw sample score |
| Random Forest | 4,008 labelled | Use the same summaries and estimate fault probability with balanced class weights |

Use 200 trees per forest. Each LSTM has 32 encoder units and an eight-unit dense representation. The autoencoder has a 32-unit decoder. Start with 20 epochs, batches of 64, Adam at 0.001, and seed 42. These are fixed initial settings. No stopping rule uses reserved data. Run all four detectors with core sensors and again with flows. The comparisons change both the learning objective and access to labels. They cannot isolate either factor on its own. Treat any further seed repeats as checks on training stability, with no selection of the best seed.

## Alarm and reporting rules

1. Set a separate threshold for every configuration from its 422 healthy validation scores. Use the fifth-largest score and flag only scores strictly greater than it. This permits at most four flagged windows, or 0.948% of the calibration sample. Equal scores remain together.
2. Freeze the models, sensor sets, screening, thresholds and metrics before scoring the main test. Use one final comparison across all prespecified configurations. Do not tune from mild test errors. Save the fitted model, exact dependencies, preprocessing, scores and source identifiers.
3. For each mild fault, divide the number of flagged windows by the number of retained windows in its run. Take the unweighted mean of those six recalls. Show each numerator and denominator. Show the separate `cf6` fraction under its own heading.
4. Count false alarms across the 423 healthy test windows and report the two healthy runs separately. Consecutive flagged windows form one burst only while run, segment and source-row continuity hold. Divide bursts by observed healthy hours. Each window contributes its last timestamp minus its first plus one nominal sample interval. This estimates 28.203 hours of healthy test coverage. Gaps and discarded tails contribute no exposure.
5. Include overall recall, precision, F1 and confusion counts as secondary metrics. One false-positive window changes the test rate by about 0.24 percentage points. Equal calibration budgets do not ensure equal test rates. The experimental class balance affects precision. If no alarm fires, precision is undefined.
6. Retain all results, including low recall, high false alarms and sensitivity to sensors. Avoid significance claims based on thousands of correlated windows from only a few runs. A second machine or repeated independent mild trials would strengthen the evidence.

## Dashboard handoff

The planned RP-1043 view should identify the selected run and sensor set, plot score and calibrated cutoff against within-run elapsed time, show gaps, and distinguish window alarms from bursts. Summarize all six recalls and both healthy controls separately. Use the saved score files and thresholds. M100 health alerts remain on their own view. No outcome should appear until a completed experiment supplies it.
