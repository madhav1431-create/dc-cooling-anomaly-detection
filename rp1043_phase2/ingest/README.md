# Analyze a CSV locally

The optional Streamlit app opens on **RP-1043**. Choose **FrostByte** for independent temperature snapshots. Each mode uses its own CSV format and scoring rules. Switching datasets clears the previous FrostByte results, so download any predictions you want to keep first.

## FrostByte snapshots

From the repository root, install the small set of [dashboard dependencies](../../frostbyte/requirements.txt) and start the app. The bundled FrostByte model runs without RP-1043 training files.

```powershell
python -m pip install -r frostbyte/requirements.txt
python -m streamlit run rp1043_phase2/ingest/app.py --server.address 127.0.0.1
```

1. Select **FrostByte** and download its CSV template. Supply one steady-state snapshot per row, with eight finite temperatures in °C. Use UTF-8 and commas. The limit is 10 MB and 25,000 readings.
2. Match the water inlets and outlets (`TEI > TEO`, `TCO > TCI`), refrigerant temperatures (`TRC > TRE`) and compressor suction and discharge channels (`T_suc`, `TR_dis`). The app rejects the entire upload if a required value is invalid. These checks cannot establish sensor quality or units.
3. Choose **Analyze snapshots**. Switch between **Guarded v4** (default), **Sensitive v4** and **Improved v5** to see the warning totals and affected rows. The three rules share a proposed diagnosis. Only v5 changes the condenser flow warning using the two temperature checks. Reduced condenser flow and condenser fouling are different faults.
4. **Review** means there is a suggested fault without an alarm. There is no time-based confirmation in this mode. The prediction download always includes all rows, three warning flags, the v5 reason and the selected rule and status. The diagnosis codes are `fwc` for reduced condenser flow, `fwe` for reduced evaporator flow, `rl` for refrigerant leak, `nc` for non-condensable gases and `normal`.
5. Open **Research comparison** to compare the original and repeat experiments under different inlet conditions. These studies repeatedly sampled one chiller. The values describe those experiments, separate from the selected upload. Most mild cases were missed. Some inlet groups exceeded the 1% false alarm target. Independent simulated noise with a standard deviation of 0.02 °C pushed the saved v5 model to 1.14% mean false alarms. Use the model only for research.

Run the dashboard integration tests from the repository root with `python -B -m unittest rp1043_phase2.ingest.test_frostbyte_ui`.

## RP-1043 recordings

The [standalone dashboard](../dashboard/ChillerScope.html) replays the lab study without installing anything. For RP-1043 scoring, install the [full local dependencies](../requirements-local.txt), create the [training artifacts](../REPRODUCE.md) and run from the Phase 2 root.

```powershell
python -m streamlit run ingest/app.py --server.address 127.0.0.1
```

On Windows, you can also run `./ingest/start.ps1 -Python "path-to-your-python.exe"` in PowerShell to use a specific environment and automatically include local dependencies.

Download the [CSV header](template.csv), add one recording in chronological order and choose **Analyze recording**. Use the exact column names and units in the template. The header contains time in seconds, Unit Status and 23 sensor values. The readings include temperatures and temperature differences in Fahrenheit, pressure in psi, flow in US gallons per minute, power in kW and current in amperes. No true fault labels are required. Use comparable instrumentation and confirm the sensor meanings before interpreting scores.

- Use one machine per file. Separate runs must have a time break or a non-running row. Status 20 means running in RP-1043. Samples need valid measurements and power from 1 to 200 kW.
- Each decision uses 24 samples spaced 5 to 15 seconds apart. A gap, non-running row or restart resets the history. Partial windows are counted and left out. Malformed, missing or non-finite values cause an error.
- The local app reads the file in memory. The private replay site does not receive it. The raw class scores in the download are available even when the display waits for confirmation.
- The model assumes one known fault or healthy operation. A refrigerant shortage does not establish why refrigerant is missing. A use on another chiller needs its own labeled validation.

The original detector is the default. Select **Use the thermal trend detector (experimental)** to enable the improved detector with **Filter inconsistent thermal warnings** checked. Clear the second checkbox to reproduce the earlier version. The equivalent command-line options are `--trend` and `--unfiltered-trend`. Both modes require the [trend selection step](../REPRODUCE.md).

In trend mode, the export preserves the original score and warning, raw trend score and unfiltered warning, the filter reason and final warning. A score above the threshold can be withheld when the thermal evidence conflicts. The filter can suppress a base warning or a trend addition. See the [comparison and limitations](../reports/CONSISTENCY.md).

For command-line use, supply a new output path. Add `--baseline` for Extra Trees or `--specialist` for just the thermal model. The default is Combined.

```powershell
python -B -m ingest.predict readings.csv --output predictions.csv
```
