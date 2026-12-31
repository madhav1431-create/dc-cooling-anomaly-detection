# Frozen FrostByte models

The files contain numerical arrays and JSON settings. The loaders check the [expected SHA-256 values](../inference.py) before decoding, with object loading disabled. Model parameters are derived from the data. No raw records, training-row identifiers, pickled objects or executable model files are included.

| File | Content |
|---|---|
| [forest.npz](forest.npz) | 160 pooled Extra Trees, thermal feature medians and scales for the 50-label fit |
| [settings.json](settings.json) | Healthy references, v4 warning limits, v5 checks, thresholds and comparison settings |
| [transfer.npz](transfer.npz) | Six historical comparators and their frozen cutoffs, organized by method name |

## Preferred research example

The [inference module](../inference.py) returns all three dashboard rules. The fit uses training seed 42 and healthy calibration order 0. The model uses ten engineered features from eight Celsius measurements. The proposed diagnosis combines the forest output with deviations from healthy operating behavior. The raw evidence score is not a probability. The **guarded v4** rule is the default, with **sensitive v4** and **improved v5** selectable for comparison.

From the repository root, use a new output path.

```powershell
python -m frostbyte.inference frostbyte/example_synthetic.csv predictions.csv
```

CSV records are numbered from 2, counting the header as record 1. The reason field explains the v5 decision for a reduced condenser flow candidate. Other diagnoses keep the guarded decision.

## Historical models

The [comparators](../comparators.py) support a separate command for replaying the initial transfer experiments. The warning score here is one minus the healthy-class probability. If an alarm occurs with a healthy top class, the displayed class is uncertain.

| Method | Source and target training | Capacity inputs |
|---|---|---|
| `original` | RP-1043 only, 300 trees | No |
| `pooled_temp` | RP-1043 and 200 FrostByte examples, 160 trees | No |
| `pooled` | RP-1043 and 200 FrostByte examples, 160 trees | Yes |
| `trees` | 200 FrostByte examples, 160 trees | Yes |
| `tuned` | Source network fine-tuned on 200 FrostByte examples | Yes |
| `scratch` | Network trained on 200 FrostByte examples | Yes |

```powershell
python -m frostbyte.comparators pooled_temp frostbyte/example_synthetic.csv earlier.csv
```

For the capacity variants include positive `Cond_Capacity` and `Evap_Capacity` in kW. Each corresponding water temperature change must exceed 0.05 K. The inferred flow indicators can expose deliberately imposed restrictions. Do not fill missing capacities with constants.

## Release verification

Both the 50-label model and the historical comparators were checked against the original fitted implementations on all 5,000 FrostByte readings. Probability comparisons used an absolute tolerance of 1e-12. Predictions and alarm flags matched exactly. This is a software equivalence check, including development data. Performance estimates use the [specified evaluation folds](../paper/README.md).

The forest representation records tree roots, children, feature indices, thresholds and leaf class weights. Neural networks store weights and biases for two ReLU hidden layers and a softmax output. The [snapshot exporter](../snapshot.py) packs fitted forests. Rebuilds use a separate output directory to keep the shipped files frozen.
