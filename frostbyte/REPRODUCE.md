# Reproduce the FrostByte study

Run from the repository root using Python 3.12. The examples use PowerShell. Choose new output paths. Neither the dashboard nor the aggregate checks need a GPU, original datasets or fitted RP-1043 models.

## 1. Verify the release without the datasets

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r frostbyte/requirements.txt
python -B -m unittest frostbyte.test_release frostbyte.validation.test_validation rp1043_phase2.ingest.test_frostbyte_ui
python -B frostbyte/validation/validate.py --paired-only
python -B -m frostbyte.inference frostbyte/example_synthetic.csv demo-scores.csv
```

The seven example rows were constructed for testing. The improved rule adds a warning at CSV row 4 and removes one at row 5. The tests also verify pack integrity, row order, invalid inputs, paired statistics, result aggregation, views and downloads. See the [model card](frozen/README.md) for historical models.

## 2. Replay the frozen sensor stress tests

Obtain the original [FrostByte release](https://doi.org/10.15771/1894) by Ron van de Sand and Jörg Reiff-Stephan. Keep the raw CSV outside the repository. The code checks the SHA-256 digest `5fff4eec0298f8ea0604434974654f6be77f046b1ea2c20533edca82c6894fdb`. Re-saving it in a spreadsheet can change the bytes. Set the example path to the actual file.

```powershell
$csv = "D:\datasets\FrostByte_2019.csv"
python -B frostbyte/validation/validate.py --csv $csv --output frostbyte/runs/stress
```

This evaluates the single frozen example on the main held-out groups. It takes several minutes on a CPU. Compare the two output files to [stress.csv](validation/stress.csv) and [paired.csv](validation/paired.csv). Running the scorer on the entire source CSV and treating every row as a test example would mix development with evaluation.

## 3. Prepare the RP-1043 source for training

Use a fresh checkout. Download the [version 1 source archive](https://doi.org/10.6084/m9.figshare.28435232.v1) and place the unchanged `ASHRAE RP-1043.zip` under `RP-1043/` at the root. Keep raw files out of Git. Follow the original [preparation protocol](../rp1043_phase2/REPRODUCE.md) for the full RP-1043 project. The FrostByte rebuild needs only the following subset.

```powershell
python -m pip install -r frostbyte/requirements-research.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONHASHSEED = '42'
Set-Location rp1043_phase2
python -B prepare.py
python -B -m improvement.data development
Set-Location ..
```

If prepared files already exist, use those verified files and skip preparation. Each research command accepts `--phase` pointing to a trusted prepared `rp1043_phase2` directory. The training code reads the 13th sample from each selected training window. FrostByte snapshots have no temporal ordering.

## 4. Rebuild the saved detector and repeat the paired test

```powershell
python -B -m frostbyte.train rebuild --csv $csv --out frostbyte/runs/rebuild
python -B -m frostbyte.train fresh --csv $csv --out frostbyte/runs/repeat
```

The first command fits the model, exports numeric parameters, checks the portable forest against the fitted estimator, then verifies diagnosis and warning parity against the frozen example. It writes [saved-run metrics](results/saved_run.csv). The second reproduces [repeat comparisons](results/fresh_comparison.csv), [per-draw results](results/fresh_draws.csv) and [condition counts](results/fresh_conditions.csv).

The main fit, calibration and evaluation group IDs are `[0,2,4,6]`, `[5,7]` and `[1,3,8]`. The ID is three times the nearest evaporator inlet index in [5, 10, 15] °C plus the nearest condenser inlet index in [23, 28, 33] °C, using zero-based indices. Each training draw samples 40 records per class without replacement then keeps the first ten per class after shuffling. Of ten extra healthy rows, five extend the reference and five set limits. The repeat uses seeds 501–512 for the main split and 501–503 for rotations, five calibration orders each. The same 1,624 main test rows recur.

## 5. Recreate the historical investigations

These are independent commands with potentially longer runtimes. Use `v2-main`, `v3-main`, `v4-main` or `v5-main` for the first split and training seed only. Those quick checks do not estimate between-seed variation.

```powershell
python -B -m frostbyte.transfer v1 --csv $csv --out frostbyte/runs/v1
python -B -m frostbyte.transfer v2 --csv $csv --out frostbyte/runs/v2
python -B -m frostbyte.transfer v3 --csv $csv --out frostbyte/runs/v3
python -B -m frostbyte.warnings_study v4 --csv $csv --out frostbyte/runs/v4
python -B -m frostbyte.warnings_study v5 --csv $csv --out frostbyte/runs/v5
```

| Run | What to compare |
|---|---|
| v1 | External counts and cutoff against [transfer results](results/v1_transfer.json). Source-test metrics require the optional frozen RP-1043 evaluation cache. |
| v2 | Per-fold outcomes and pooled [12-method comparison](results/v2_comparison.csv). The main selection used calibration balanced accuracy plus macro F1 among the transfer candidates. |
| v3 | Six nested label budgets for six methods. Compare [mean scores](results/v3_learning_curves.csv) and [paired gains](results/v3_paired_comparisons.csv) by design, method and label count. |
| v4 | [Original](results/v4_comparison.csv), [adaptive](results/v4_adaptive_comparison.csv) and [guarded](results/v4_guarded_comparison.csv) results share one output table. Extra −1 uses all eligible calibration rows. |
| v5 | [Initial rule screen](results/v5_comparison.csv) and [revised warning study](results/followup_comparison.csv), including additional per-draw and per-pair counts. |

Use the named columns and group keys when comparing CSVs. Some scripts consolidate original tables and omit redundant fields. Training and floating-point output may vary across software versions or hardware. The release was checked with the pinned Python packages. The [statistical design](validation/DESIGN.md) and [research draft](paper/README.md) explain the limits of repeated evaluations on a familiar dataset.
