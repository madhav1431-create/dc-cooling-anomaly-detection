# RP-1043 data checks

**Build rp1043-mild-v1 · 22 December 2026**

The original [Figshare archive](https://doi.org/10.6084/m9.figshare.28435232.v1) matched the SHA-256 recorded in [protocol.json](protocol.json). Its 59 experiment workbooks matched 59 distinct experiment-log rows. Twelve reference runs and 24 single-fault runs qualified for this comparison. The manifest lists a reason for each of the other 23 runs, including aborted, mixed, modified and out-of-scope experiments.

## From raw rows to complete windows

| Stage | Rows retained | Reason for change |
|---|---:|---|
| Source records in 36 runs | 186,876 | One sheet of continuous measurements per run |
| Status 20 | 184,000 | Drop 2,876 records in other states |
| Complete inputs and 1–200 kW | 183,986 | Drop 11 below range and 3 above range. All selected fields were finite |
| Complete 24-reading windows | 182,280 | Drop 1,706 readings left over at segment ends |

The source clock repeated 126 times. These repeats are included in the 133 intervals below five seconds. Another 99 intervals exceeded 15 seconds. The longest was 150 seconds. The builder starts a new segment after each invalid row or out-of-range interval. It preserves source order, keeps intervals of exactly five and 15 seconds, and leaves gaps unfilled.

**Independent replay passed.** A second implementation read each source row in order. It checked 182,280 timestamps and 1,640,520 sensor values at the stored 32-bit precision. All 7,595 windows matched. No repeated nine-sensor windows, crossing of time breaks, overlapping source rows or shared runs between partitions were found.

## Operating-state check

All 36 experiments entered and left code 20 once. Median power rose from effectively zero to 30.69 kW at entry. Immediately after entry it ranged from 28.08 to 34.42 kW. At exit the median fell from 54.02 to 37.68 kW. Power sometimes persisted beyond the selected state. The code identifies a useful operating interval for this analysis. It cannot establish exact shutdown time or a stable load.

Each run also has 27 reference operating points. All 972 reference records were in state 20. For each point, the check found the closest same-run window mean across the four water temperatures. The median of the 36 per-run median root mean square differences was 0.023 °F. The largest nearest difference was 0.221 °F. This checks temperature coverage only. A reference point can match multiple windows and has no timestamp linking it to a particular window. Changing loads remain in the operating data.

## Training-only finding

The eight healthy training runs supplied 40,608 readings. Their average condenser flow was 268.13 gpm with a standard deviation of 1.91 gpm. Average evaporator flow was 215.08 gpm with a standard deviation of 0.95 gpm.

| Training run | Affected measurement | Run mean | Shift from healthy mean in healthy standard deviations |
|---|---|---:|---:|
| 20% condenser-flow reduction | Condenser flow | 215.64 gpm | −27.53 |
| 20% evaporator-flow reduction | Evaporator flow | 175.93 gpm | −41.22 |
| 20% condenser fouling | Condenser flow | 265.22 gpm | −1.53 |

Flow alone distinguishes some training conditions very strongly. A model could score well on those conditions while missing other faults. Keep the seven-sensor comparison primary, publish the nine-sensor results alongside it and report individual fault families. These descriptive differences say nothing yet about model performance.

## Verification record

- All 18 unit and integration checks passed with Python 3.11, NumPy 2.4.6 and xlrd 2.0.2. They cover invalid rows, clock breaks, split identity, file checksums, scaling, both sensor sets, pump exclusions, strict threshold ties and alarm bursts.
- The four model constructors succeeded for both sensor sets on CPU using the available Python 3.12 environment with TensorFlow 2.21.0 and scikit-learn 1.9.1. The binary LSTM outputs one value per window. The autoencoder returns 24 × 7 or 24 × 9 values.
- Source checks inspected reserved data for integrity only. Later, all 12 fitted configurations reproduced validation scores exactly after loading. Independent checks of all 36 saved score files passed. See the [model comparison](reports/RESULTS.md).
