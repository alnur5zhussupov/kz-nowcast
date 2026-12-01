# Kazakhstan GDP nowcast and USD/KZT forecasts

**Author:** Alnur Zhussupov · Python · data through 7 November 2026

A weekly nowcast of Kazakhstan's real GDP, built from public data, plus a set of honest tests of what does and does not help forecast the tenge.

## What it does

1. **Collects the data.** Scripts download the National Bank's official USD/KZT rates, its monthly FX market messages, interventions, National Fund operations and non-resident bond holdings. Statistics come from the Bureau of National Statistics, the World Bank, the US EIA and Yahoo Finance.
2. **Builds the panel.** Messy official tables (old `.xls` files, spaced thousands, decimal commas, footnote markers glued to numbers) become one monthly panel and one quarterly GDP series.
3. **Nowcasts GDP** with a mixed-frequency Bayesian VAR written from Schorfheide and Song (2015): quarterly GDP is treated as the average of a latent monthly series, estimated by a Gibbs sampler. Monthly inputs are industrial production, retail trade, pipeline freight, the National Bank's business activity index, CPI and the BNS short-term economic indicator.
4. **Tests itself in pseudo real time.** For 2019–2026 the model sees only the data that would have been published on each date. Parameters are re-estimated each December, as in live use. Forecasts are scored against simple benchmarks.
5. **Forecasts USD/KZT** one to three months ahead with monthly BVARs and direct regressions, and checks whether official flow data (National Fund sales, interventions, non-resident bond purchases), interest-rate spreads or calendar effects add anything over a no-change forecast.

## Main results

**GDP nowcast** (RMSE of quarter-on-quarter growth, pp, 26 quarters, 2020 excluded):

| Timing | Model | AR(1) | Historical mean |
|---|---|---|---|
| 60 days before quarter end | 2.14 | 1.96 | 2.06 |
| At quarter end | 1.90 | 1.96 | 2.06 |
| 15 days after | 1.83 | 1.96 | 2.06 |
| 30 days after | 1.81 | 1.96 | 2.06 |

- The model beats the benchmarks once the quarter's monthly data come in, but the gain is modest and not statistically significant (Diebold–Mariano). Early in the quarter it does no better than an AR(1).
- For year-on-year growth 15 days after quarter end, the model's RMSE is 1.77 pp against 1.94 pp for the official short-term economic indicator (22 quarters).
- Live estimate on 7 Nov 2026: 2026 growth 5.1% (80% band 4.0–6.2%), Q3 2026 at 6.2% y/y.

**USD/KZT:** the main finding is negative.
- No model beats a no-change forecast from the last month-end rate. Mean absolute error one month ahead is 6.0 tenge for no change against 8.4 tenge or more for the BVARs.
- Official flow data do not improve forecasts out of sample.
- The spread between the base rate and US bills is strongly related to future tenge moves in sample, but that link brings almost no out-of-sample gain.

`check_recovery.py` verifies the sampler on simulated data: it recovers a hidden monthly series from quarterly averages (correlation 0.94 against 0.92 for simple interpolation).

## Repository structure

```
code/00*_fetch_*     data downloads (National Bank, Yahoo Finance)
code/01*_build_*     raw files → data/processed/
code/mfbvar.py       mixed-frequency BVAR (Gibbs sampler)
code/vintage.py      data as it looked on a given date (release lags)
code/02_backtest.py  pseudo-real-time backtest; 03_evaluate.py scores it
code/04_nowcast.py   live weekly nowcast and news decomposition
code/05*_fx*.py      USD/KZT models and tests
code/06_page_data.py summary tables in output/page_data/
code/run_*.sh        batch runs used for the results
data/                raw downloads and processed panels (see data/README.md)
output/              backtests, evaluations and the latest nowcast
```

## How to run

Python 3.10+ (`pip install -r requirements.txt`). `01_build_data.py` also calls R with the `readxl` package to read legacy `.xls` files.

```bash
bash code/00d_fetch_yahoo.sh               # Yahoo series (not stored in the repo)
python3 code/01_build_data.py              # rebuild the panel
python3 code/01b_build_flows.py
python3 code/04_nowcast.py 2026-11-07      # live nowcast for a given Friday (~20 min)
python3 code/03_evaluate.py                # score the stored backtests
python3 code/06_page_data.py               # summary tables
```

Full backtests (`code/run_all.sh`, `code/run_final.sh`) run many MCMC chains in parallel and take several hours.

## Notes

- Backtests use the latest data vintage cut at estimated release dates. Past revisions are not reproduced, because earlier first estimates are not archived.
- Results depend on random draws. Fixed seeds make reruns match to rounding.
