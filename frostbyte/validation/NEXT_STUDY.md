# Independent validation plan for the frozen detector

**Independent testing awaits compatible measurements.** FrostByte was independent of the initial RP-1043-only training. Its use in choosing the improved model means another randomized split of FrostByte cannot settle performance on new equipment.

## Candidate screening

| Source checked | What is available | Why we excluded it from independent confirmation |
|---|---|---|
| [NIST IBAL sample](https://www.nist.gov/el/beed/intelligent-buildings-agents-project/data/sample-experimental-thermal-storage-data) | Two days of ice storage operation, water-side readings, flow rates and controls | The release does not supply the four required refrigerant temperatures together with confirmed mild flow-restriction labels. A change of operating mode cannot serve as a fault label. |
| [Berkeley Lab chiller plant](https://faultdetection.lbl.gov/dataset/simulated-chiller-plant/) | A simulated plant with labeled control and equipment faults | The [scenario inventory](https://fdddata.lbl.gov/data/Simulated_LBNL_FDD_Data_Sets_Chiller_Plant/LBNL_FDD_Data_Sets_Chiller_Plant.pdf) describes a simulation, including bypass-valve and cooling-tower faults. These are different interventions from measured mild condenser flow restrictions. |

These checks do not rule out other releases. A new data collection or a documented compatible source would address this gap.

## Lock before evaluating

1. Record the Git commit, [frozen model digests](../inference.py), measurement units, sensor mapping, stable-operation criteria and acceptable missingness before viewing labels. Do not retune v4 or v5 during the test.
2. Collect simultaneous readings for the [eight named temperatures](../README.md). Keep independent run identifiers, start and end times, machine identity, load, operating mode, flow measurements, sensor uncertainty and maintenance observations as metadata. Use measured flow relative to normal at the same condition to define and document severity. Do not use the model's alerts as labels.
3. Obtain verified healthy operation and independent mild condenser flow episodes across load and inlet-temperature ranges. Include other independently identified faults where possible. Keep entire runs together. If site calibration is studied, quarantine separate healthy runs and report that as a distinct adaptation experiment.
4. Compare the frozen guarded and improved decisions on the same eligible rows. Count correct mild warnings, all detected faults, healthy warnings and rejected readings by machine and inlet condition. Report counts and uncertainty by independent run, time to warning, false warnings per healthy operating hour and the event grouping rule. Retain raw counts for missed episodes.
5. Report results against the strict below-1% healthy snapshot target, with uncertainty. If the sample is too small to support that claim, report it as inconclusive. A working alarm policy also needs separate validation of persistence and sensor quality.

The current snapshot experiment has no event timestamps. Its simulated sensor perturbations are sensitivity checks. They cannot stand in for these measurements.
