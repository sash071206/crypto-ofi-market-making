# Order-flow imbalance and market making in crypto

Code and results for the working paper **"Order-Flow Imbalance and Market Making in Crypto: Evidence from Large- and Small-Tick Binance Pairs"**.

The project records 32 days of Binance spot order books and trades for three pairs that differ sharply in relative tick size, then asks:

1. Does the weighted mid-price beat the mid as a fair value, and does this depend on tick size?
2. How much of short-horizon price change does order-flow imbalance (OFI) explain, and does the price-impact / depth relation of Cont, Kukanov and Stoikov (2014) hold in crypto?
3. How much of the next price move is predictable, and how fast does that decay?
4. Can a passive market maker turn this into profit once queue position, latency and adverse selection are modelled?

## Data

| | |
|---|---|
| Venue | Binance spot, public websocket (no API key) |
| Pairs | BTCUSDT (small tick), SOLUSDT and DOGEUSDT (large tick) |
| Streams | `depth20@100ms` (top 20 levels, every 100 ms) and `aggTrade` |
| Sample | 32 full UTC days, 7 Nov to 8 Dec 2026 |
| Recorder | AWS EC2 (Tokyo), local receive time stamped on every message |
| Size | 14.7 GB raw, 2.77 GB after compaction (top 5 levels + top-10 total size) |

The data itself is **not** in this repository because of its size. `recorder/record_binance.py` records it again for any period and any symbols.

## Main results

| | BTCUSDT | SOLUSDT | DOGEUSDT |
|---|---:|---:|---:|
| Time at one-tick spread | 99.59% | 99.98% | 99.96% |
| Tick relative to price | 0.0017 bps | 1.39 bps | 1.73 bps |
| Weighted-mid error reduction (1 s) | 0.02% | 3.85% | 2.60% |
| R² of OFI, 10 s intervals | 58.2% | 62.9% | 64.9% |
| R² of trade imbalance, 10 s | 21.5% | 19.2% | 14.8% |
| Out-of-sample AUC, imbalance, 0.5 s | 0.785 | 0.811 | 0.845 |
| Join-the-best P&L per notional (before fees) | −1.38 bps | −1.85 bps | −2.41 bps |
| 1 s markout per fill (join-the-best) | −1.25 bps | −1.63 bps | −1.90 bps |

- OFI explains most contemporaneous price change, close to the equity results of Cont, Kukanov and Stoikov (2014).
- Predictability is real but decays within seconds and is carried mainly by the current queue imbalance.
- Naive, Avellaneda–Stoikov and signal-skewed market makers all lose money on almost every test day, at every fee level and at 100 or 200 ms delay. Adverse selection (1.3 to 1.9 bps per fill) far exceeds the spread captured.

## Repository layout

```
recorder/
  record_binance.py    live recorder (depth20@100ms + aggTrade), writes Parquet, auto-reconnects
  compact.py           shrinks raw files to one depth file and one trade file per pair and day
  check_spreads.py     quick spread / volume check used to choose the pairs
src/
  load.py              loads one pair-day, trims to exact UTC bounds
  checks.py            bad-row checks (crossed, locked, empty side, off-tick, out of order)
  report.py            data-quality table                       -> results/data_quality.csv
  features.py          100 ms grid, forward-fill, staleness mask, weighted mid
  spread_hist.py       spread distribution                      -> results/spread_summary.csv
  fair_value_test.py   weighted mid vs mid as predictor         -> results/fair_value_test.csv
  trade_flow.py        signed volume, intraday profile          -> results/flow_corr.csv, typical_hour.csv
  day_check.py         per-day, per-hour checks                 -> results/day_hour.csv
  ofi.py               CKS OFI, 30-min window regressions, depth fit -> results/ofi_*.csv
  predict.py           out-of-sample prediction and decay       -> results/predict.csv
  backtest.py          queue-aware market-making backtester (join-best, A-S, signal)
  fill_toxicity.py     markouts by own-side queue share         -> results/fill_toxicity.csv
  risk_report.py       daily risk, fees, latency stress         -> results/risk_report.csv
  polish_figures.py    final versions of the paper figures
results/               every table in the paper as CSV
paper/figures/         every figure in the paper
```

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt

# 1. record (runs until stopped; --minutes for a short test)
python recorder/record_binance.py --symbols btcusdt solusdt dogeusdt
python recorder/compact.py

# 2. data quality and descriptive results
python src/report.py
python src/spread_hist.py
python src/fair_value_test.py
python src/trade_flow.py
python src/day_check.py

# 3. order-flow imbalance and prediction
python src/ofi.py
python src/predict.py

# 4. backtests (train days 26-27 Nov for tuning, test 29 Nov - 8 Dec)
python src/backtest.py join
python src/backtest.py as tune
python src/backtest.py as
python src/backtest.py imb tune
python src/backtest.py imb
python src/backtest.py join stress      # 200 ms delay

# 5. fill toxicity, risk report, figures
python src/fill_toxicity.py
python src/risk_report.py
python src/polish_figures.py
```

Scripts expect the compacted data in `data/compact/<symbol>/` and should be run from the repository root.

## Backtester in brief

- One bid and one ask of about $1,000, inventory capped at five orders' worth.
- Quotes revised once per second; new orders become active after 100 ms (200 ms stress).
- An order joins the back of the displayed queue and fills only after aggressive volume has consumed the queue ahead of it, or when trades print through its price.
- Edge is measured against the mid just before each fill; adverse selection by 1 s and 5 s markouts.
- Fees applied afterwards (0, 1, 2 and 7.5 bps).

## References

- Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
- Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
- Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.
- Gould, M. D. and Bonart, J. (2016). Queue imbalance as a one-tick-ahead price predictor in a limit order book. *Market Microstructure and Liquidity*, 2(2).
- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance*, 18(12), 1959–1966.

## License

MIT, see [LICENSE](LICENSE).
