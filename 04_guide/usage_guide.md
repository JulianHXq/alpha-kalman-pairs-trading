# Usage guide

The repository is a pure-Python study of a causal Kalman hedge on one ETF pair.
There are no notebooks. Every threshold, ticker, date, noise parameter, and
cost is read from `01_code/config.yaml`.

The numbered directories are the pipeline, in order:

| Directory | Role |
| --- | --- |
| `00_data/` | Inputs. `raw/` holds the adjusted closes downloaded from Yahoo Finance. `processed/` holds the aligned in-sample and out-of-sample levels and log prices. |
| `01_code/` | Configuration, library, scripts, and tests. |
| `02_output/` | Results. `tables/` holds CSV and LaTeX fragments. `figures/` holds the PDF and PNG charts. |
| `03_temp/` | Scratch space. The directory is kept; its contents are gitignored. |
| `04_guide/` | This note, the LaTeX write-up, and the bibliography. |

Run everything from the repository root so the relative paths resolve.

```bash
python -m pip install -r requirements.txt
python 01_code/main.py
python -m pytest 01_code/tests -q
```

`main.py` downloads the pair, writes the data panels, runs the in-sample
cointegration tests, filters the hedge through the full window, backtests the
lagged signal, and exports tables and figures.

The two scripts do the same jobs on their own:

```bash
python 01_code/scripts/01_run_cointegration.py
python 01_code/scripts/02_generate_plots.py
```

The cointegration script stops after the statistical tables. The plot script
refits the strategy and writes only the figures.

## What the backtest is allowed to know

The signal dated \(t\) is a function of prices up to the close of \(t\). The
weights that earn the simple return from \(t-1\) to \(t\) use the signal and
the filtered hedge from \(t-1\). Cointegration statistics are computed on the
in-sample window only. The out-of-sample window continues the same recursion;
it does not refit a static hedge on out-of-sample prices.

`01_code/tests/test_kalman_and_bias.py` checks three facts:

- the filter matches a hand-computed update, including
  \(Q = \delta/(1-\delta) I_2\), and it recovers a known intercept and slope
  on synthetic cointegrated data;
- replacing prices, and replacing signals, after date \(t\) leaves the state,
  the signal, and the book at \(t\) unchanged;
- on any day with positive turnover, net return is strictly below gross
  return. The same is true on days that are in the market with no rebalance,
  because the short borrow still accrues.

## Research note

The note reads the tables and figures that `main.py` has already written.
From `04_guide/`:

```bash
pdflatex research_note
bibtex research_note
pdflatex research_note
pdflatex research_note
```

Paths inside the note are relative to `04_guide/`. Compiling from another
directory will not find `../02_output/`.
