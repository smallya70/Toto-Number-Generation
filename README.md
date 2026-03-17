# Toto Number Comparison Tool

This workspace includes a Python script that reads historical Toto draws from `Toto-16-03-2026.xlsx` and compares these 6-number selection methods:

- frequency ranking
- recency-weighted ranking
- hot-cold blend
- gap analysis
- Markov analysis
- gradient boosting
- Monte Carlo simulation

## What the script does

- Loads the `Data` sheet from the Excel workbook
- Uses the six winning numbers from each past draw
- Produces recommendations from frequency, recency-weighted, Markov, gradient boosting, and Monte Carlo methods
- Adds hot-cold and gap-based recommendations
- Runs an optional rolling backtest on recent draws to compare average hit counts and simplified estimated ROI
- Prints the top Monte Carlo combinations and summary statistics
- Can export results to Excel

This is a comparison and ranking tool, not a true predictor of future fair lottery results.

## Run it

From this folder, run:

```powershell
python .\toto_monte_carlo.py
```

To export the results to Excel:

```powershell
python .\toto_monte_carlo.py --export --export-file .\toto_analysis_export.xlsx
```

## Useful options

```powershell
python .\toto_monte_carlo.py --simulations 200000 --recency-decay 0.998 --pair-weight 0.4 --seed 1234 --top 20 --backtest-draws 100 --backtest-simulations 1500
```

Example with include/exclude rules and a custom candidate pool target:

```powershell
python .\toto_monte_carlo.py --include 22,31 --exclude 49 --candidate-pool-target 2500
```

Example with a custom number pool:

```powershell
python .\toto_monte_carlo.py --pool 1,2,3,4,5,6,7,8,9,10 --skip-backtest
```

- `--simulations`: how many Monte Carlo draws to run
- `--recency-decay`: closer to `1.0` means older draws still matter more
- `--pair-weight`: increases or decreases the influence of historically common pairs
- `--seed`: makes results reproducible
- `--top`: how many simulated combinations to print
- `--backtest-draws`: how many recent draws to use when comparing methods
- `--backtest-simulations`: Monte Carlo simulations per backtest step
- `--include`: comma-separated numbers that must appear in each generated set, limited to 6 numbers
- `--exclude`: comma-separated numbers removed from the candidate pool
- `--pool`: optional custom number pool; when provided, candidate combinations are generated only from this pool
- `--candidate-pool-target`: target number of unique candidate sets for ensemble scoring, between `1000` and `5000`
- `--skip-backtest`: skip the method comparison backtest if you only want current recommendations
- `--export`: write recommendations, top combinations, and backtest results to Excel
- `--export-file`: output workbook path for the export

## Streamlit interface

You can also run a simple web interface:

```powershell
python -m streamlit run .\streamlit_app.py
```

If you prefer a shortcut in PowerShell:

```powershell
.\start_streamlit.ps1
```

The interface lets you:

- use the local workbook or upload another one
- change simulation and backtest parameters
- optionally include or exclude specific numbers before scoring
- validates include-number input early and limits include picks to 6 numbers
- optionally use a custom number pool so the engine explores only combinations built from those numbers
- save full constraint presets to a local `saved_constraint_presets.json` file in the workspace and export them into the Excel workbook on the `Saved Presets` sheet
- optionally force picks from number bands like `1-10`, `11-20`, or `21-30`
- optionally narrow each decade to three custom sub-ranges for Low, Mid, and High with sliders and a live allowed-number preview
- optionally bias Monte Carlo sampling toward Low, Mid, or High with separate per-band priority weights
- optionally require minimum odd and even counts
- compare model overlap, number agreement, diagnostics, and diversified ensemble recommendations in one view
- inspect number heat maps for technique selections and Monte Carlo intensity
- explore generated combinations across techniques and diversified sets with filterable focus-number views
- download the Excel export directly

The backtest comparison is the slowest part of the app because it reruns the models many times across historical windows. For faster day-to-day use, the Streamlit interface now defaults to skipping backtest and uses lighter backtest defaults when you turn it back on.

The backtest ROI is a simplified estimate based on fixed prize assumptions and a `$1` ordinary bet cost. It is useful for relative comparison between methods, but it is not a reconstruction of actual SG Pools payouts.

## Recommendation architecture

The recommendation engine now works in three layers:

- constraint filtering
- candidate set generation
- ensemble scoring

Gradient boosting predicts per-number probabilities rather than directly outputting one final 6-number set. Markov is used as a transition score map. Monte Carlo generates a broad constrained candidate pool, and the final top sets are selected by an ensemble scorer plus a diversity-aware reranking pass.

When a custom number pool is provided, the engine switches to an exhaustive pool framework for the ensemble stage: it generates all valid 6-number candidate sets from the pool, scores every set with the model score maps, ranks them with the ensemble scorer, and then reranks the top sets for diversity and better coverage of the pool.

If you save presets in the Streamlit app, they are persisted to `saved_constraint_presets.json` in the workspace so they survive app restarts. Those same presets are also written into a separate `Saved Presets` sheet in the generated Excel file.

## Band-based range controls

Each decade bucket can now optionally enable band control with three sub-ranges.

Example for `1-10`:

- Low: `1-3`
- Mid: `4-7`
- High: `8-10`

When enabled, the selection engine only considers numbers inside those three sub-ranges for that bucket. This filtered candidate pool is used by the deterministic rankings and the Monte Carlo sampler, so the recommendations still use the existing models but stay inside the user-selected bands.

You can also assign separate priority weights to Low, Mid, and High. Those weights are applied inside the Monte Carlo sampler, which means the simulation still respects the allowed numbers but can lean harder toward one part of the selected range. A `0%` weight now truly removes that active band from Monte Carlo sampling.

The Streamlit page now shows each decade as its own card in the main layout so the sliders, previews, and weights are easier to review while testing combinations.

## Current workbook schema

The script expects these columns in the `Data` sheet:

- `Date`
- `Winning Number 1`
- `2`
- `3`
- `4`
- `5`
- `6`

The additional number is ignored for the main 6-number recommendation.