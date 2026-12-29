# ChillerScope

Open [ChillerScope.html](ChillerScope.html) in a browser. It works offline. The dashboard replays 19 recorded experiments on a single chiller. It has no connection to live equipment or automatic control systems.

## Compare the primary detectors

Choose **Performance → Detection**. The thermal trend experiment shows the original and experimental counts side by side. Select **Inspect window 22** for the 10% undercharge example. Switch the evaluation set to **Extra test** to inspect window 17 of the 6% fouling experiment. An amber message marks each extra warning. The main timeline, diagnosis, log and top metrics keep the original decisions. The performance download includes both versions.

Switch to **Stress test** and select **Inspect window 195**. The experimental filter withholds the warning shown by the original monitor. Expand **False warnings before and after filtering** under Detection to compare the healthy recordings.

[Review the consistency check](../reports/CONSISTENCY.md) or try the experimental option in the [local CSV app](../ingest/README.md).

## Follow a warning to a diagnosis

1. Start at window 145 of the 12% condenser fouling run. The menu shows the known experiment. **Predicted fault** shows the model's answer. Choose **View details** to compare them and see the seven scores. The scores rank the possibilities. They do not measure the chance that a diagnosis is correct.
2. Select **Extra Trees** under **Diagnosis model**. It shows **Uncertain**. Switch back to **Combined** and open **View details**. The thermal specialist and XGBoost agree on fouling. Expand the thermal readings to inspect changes from healthy operation. Both warnings stay the same.
3. Choose **Performance → Fault classification**. Select **Replay a new diagnosis** on the undercharge card to inspect window 17, where XGBoost and LSTM agree. Switch between the main test and validation to compare the results. Select **Matrix** to see each recorded condition and which answers the model gave. Select a model name to see what the dashboard would actually display after confirmation.
4. For a failure case, select **Stress test**, then **Replay** beside **Healthy · Reversed schedule**. At window 195, both Extra Trees and Combined incorrectly names refrigerant undercharge. The same error continues through window 198. To see how the warning began, open help, choose **Replay a pending warning** and advance from window 193.

- **Monitor** shows the selected window. Click the chart, move the slider or play the recording. At 1× each second advances one four-minute window. Gaps in the chart mark separate data segments. Temperatures are in Fahrenheit and RT means refrigeration tons. The equipment image is an illustration.
- **Alarm log** groups consecutive warnings across the complete run. Select a start time, confirmation or first diagnosis to jump to that window.
- **Performance** compares the primary and confirmed signals by recorded condition. Use the evaluation selector to keep the main, stress, extra and validation results separate. Only the main and stress tests include both fault and healthy examples independent of the main detector's calibration data.
- **Export CSV** saves the active run, filtered episodes or chosen performance comparison. The sensor table shows means. Values marked for review are included in the export alongside the applicable sensor codes.

## Model and verification

[The engine](engine.py) applies the [saved detector](../targeted/confirm.py) to original sensor windows and checks its scores against the original results. It computes each secondary status with [GapPolicy](../alarms/notifications.py). The cutoff remains 0.48365208598298726. During a change or first window after a reset, confirmation normally requires three uninterrupted warnings. A strong score or direct low-flow alarm bypasses the delay. The steady-state rule confirms immediately. Confirmations do not certify that a fault occurred.

[Fault diagnosis](../diagnosis/replay.py) runs separately. The viewer displays a name only when the warning is confirmed, a fault leads the scores with at least 55%, and it leads the runner-up by at least 15 percentage points. The CSV for the monitor also includes the raw class scores and top prediction even when the display withholds the name. See the [combined method and limitations](../reports/COMBINED.md), [local CSV app](../ingest/README.md) and [reproduction guide](../REPRODUCE.md).

Only the visual assets and derived replay travel with the browser version. All trained models stay on the project machine. To rebuild without training, use the RP-1043 project root, the verified models and prepared datasets, and an environment with [diagnosis dependencies](../requirements-diagnosis.txt). If using the existing project environment, add its local XGBoost folder for this session with `$env:PYTHONPATH = (Join-Path (Get-Location) '.local\classification')`.

```powershell
python -B -m dashboard.engine --output dashboard/viewer/dist/runs.json
python -B -m diagnosis.audit
python -B -m unittest -q
python -B -m dashboard.standalone
node dashboard/check_viewer.cjs
```

The [browser files](viewer/dist) also work through a static server. [Inter](viewer/dist/inter-license.txt) and [Lucide](viewer/dist/lucide-license.txt) are bundled with their licenses. [Source experiment data](https://doi.org/10.6084/m9.figshare.28435232.v1) · [Confirmation research](../reports/ALARMS.md)
