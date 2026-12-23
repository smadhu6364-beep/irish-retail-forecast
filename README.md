# Irish retail sales forecast: back-tested, sector by sector

Will Irish shoppers spend more this Christmas, and in which sectors? This project forecasts the CSO **Retail Sales Index** (real data, monthly, to October 2026) for 8 sectors, **proves each forecast on past data before trusting it**, and turns the result into a Christmas 2026 outlook a retail planner or bank analyst could act on.

![forecast](output/forecast_chart.png)

## Results

**1. Accuracy, 18-month rolling back-test (forecast 1-3 months ahead, only data known at the time):**

| Sector | Best model | Avg error (MAPE, in-sample) | "Same month last year" error |
|---|---|---:|---:|
| All retail (excl. motor) | SARIMA | **0.8%** | 3.0% |
| Food | SARIMA | 1.2% | 3.7% |
| Pharmacy & cosmetics | SARIMA | 2.3% | 5.1% |
| Department stores | Ensemble | 2.8% | 3.2% |
| Bars | Ensemble | 2.9% | 4.0% |
| Automotive fuel | Ensemble | 3.1% | 4.3% |
| Electrical goods | Same month last year | 3.1% | 3.1% |
| Clothing & footwear | Same month last year | 3.3% | 3.3% |

For 6 of 8 sectors a model beats the simple benchmark; for clothing and electrical goods nothing did, and the project says so rather than forcing a fancier model.

**In-sample vs held-out.** The table above picks the best model and scores it on the same 18 origins, which flatters the winner. As a check, the model is also chosen on the first 12 origins only (using only months already published by then) and scored on the last 6:

| Sector | Chosen on first 12 | Held-out MAPE (last 6) | "Same month last year" (last 6) |
|---|---|---:|---:|
| All retail (excl. motor) | SARIMA | **0.9%** | 3.8% |
| Food | SARIMA | 1.5% | 2.8% |
| Pharmacy & cosmetics | SARIMA | 2.9% | 6.6% |
| Bars | SARIMA | 2.6% | 3.1% |
| Department stores | Same month last year | 3.6% | 3.6% |
| Electrical goods | Same month last year | 3.9% | 3.9% |
| Clothing & footwear | Same month last year | 4.8% | 4.8% |
| Automotive fuel | Same month last year | 7.3% | 7.3% |

The headline holds out of sample: SARIMA still beats the benchmark by a wide margin for all retail, food and pharmacy. For department stores and fuel the ensemble's in-sample edge did not survive: chosen on earlier data, the benchmark was picked instead.

**2. Christmas 2026 outlook (December 2026 vs December 2025, value):**

| Sector | Forecast | Calibrated 95% range |
|---|---:|---|
| Pharmacy & cosmetics | +8.4% | +3.2% to +13.5% |
| All retail (excl. motor) | +5.3% | +3.2% to +7.3% |
| Food | +3.3% | +0.1% to +6.4% |
| Department stores | +0.7% | -5.4% to +6.8% |
| Clothing & footwear | 0.0% | -7.4% to +7.4% |

**What it means for a decision:** a retailer planning Christmas stock and staff should budget for growth in pharmacy/cosmetics and food, but treat clothing and department stores as flat with wide risk either way: order to last year's level and keep the option to top up, rather than building stock for growth that the data does not support.

**3. Surprises:** the monitor flags months where the actual fell outside the model's interval, e.g. automotive fuel in March 2026 came in 9.7% above forecast, pharmacy in April 2026 +9.2%. These are the months an analyst should explain before the next forecast round.

Full report: [`output/report.md`](output/report.md).

## Method

- **Data:** CSO PxStat API, table RSM08 (Retail Sales Index, value, unadjusted, 2021=100). Unadjusted on purpose: planners face the real seasonal swings.
- **Training from Jan 2022:** 2021 includes lockdown months when shops and bars were closed; leaving them in would teach the models a pattern that will not repeat.
- **Models:** seasonal naive (benchmark), Holt-Winters (damped trend, multiplicative seasonality), SARIMA(0,1,1)(0,1,1)12 on logs, and their average.
- **Selection:** best model per sector by MASE in an 18-origin rolling back-test. No model is picked on how well it fits the past. A held-out check (choose on origins 1-12, score on 13-18) reports the error without selection bias.
- **Honest intervals:** the textbook intervals held almost 100% of actuals (too wide to be useful), so the Christmas range uses the 95th percentile of each model's *real* 2-month-ahead errors instead.

```
src/fetch.py     CSO API -> tidy CSV (cached for reproducibility)
src/models.py    4 forecasting methods, all returning point + 95% interval
src/backtest.py  rolling-origin back-test, MAPE / MASE / interval coverage
src/run.py       all sectors -> report, CSVs, chart
tests/           12 pytest tests (parser, no look-ahead, held-out selection, model sanity, metrics)
```

## Run it

```bash
pip install -r requirements.txt
python src/fetch.py      # refresh from CSO (optional; cached CSV included)
python src/run.py        # ~2 minutes: back-test + forecast + report
python -m pytest -q
```

## Limits

- Value index includes price inflation; growth is not all extra volume.
- Under 5 years of post-lockdown data: one unusual December shifts the seasonal pattern.
- 18 back-test origins per sector: the calibrated ranges are a good guide, not a guarantee.

Built with AI coding tools; every number above is produced by the code from CSO data and checked by tests.
