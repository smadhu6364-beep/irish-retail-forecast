# Irish retail sales forecast (CSO RSM08)

Real CSO data to **October 2026**, 8 sectors. Training from Jan 2022 (2021 lockdown months excluded).

## 1. How good is each forecast? (18-month rolling back-test, 1-3 months ahead)

**In-sample selection:** the best model is picked on all 18 origins and scored on the same 18, so these MAPEs flatter the winner a little.

| Sector | Best model | MAPE (in-sample) | Seasonal-naive MAPE | MASE | 95% interval coverage |
|---|---|---:|---:|---:|---:|
| All retail (excl. motor) | sarima | 0.8% | 3.01% | 0.31 | 100.0% |
| Food | sarima | 1.22% | 3.69% | 0.277 | 100.0% |
| Department stores | ensemble | 2.82% | 3.18% | 0.517 | 100.0% |
| Clothing & footwear | seasonal_naive | 3.33% | 3.33% | 0.917 | 94.4% |
| Electrical goods | seasonal_naive | 3.08% | 3.08% | 0.691 | 100.0% |
| Pharmacy & cosmetics | sarima | 2.33% | 5.14% | 0.654 | 94.4% |
| Bars | ensemble | 2.85% | 3.95% | 0.495 | 100.0% |
| Automotive fuel | ensemble | 3.08% | 4.27% | 0.773 | 96.3% |

### 1b. Held-out check (no selection bias)

Model chosen on the first 12 origins (using only months published before the hold-out starts), then scored on the last 6 origins only.

| Sector | Model chosen on first 12 | Held-out MAPE (last 6) | Seasonal-naive MAPE (last 6) |
|---|---|---:|---:|
| All retail (excl. motor) | sarima | 0.93% | 3.83% |
| Food | sarima | 1.52% | 2.76% |
| Department stores | seasonal_naive | 3.57% | 3.57% |
| Clothing & footwear | seasonal_naive | 4.78% | 4.78% |
| Electrical goods | seasonal_naive | 3.89% | 3.89% |
| Pharmacy & cosmetics | sarima | 2.9% | 6.58% |
| Bars | sarima | 2.61% | 3.05% |
| Automotive fuel | seasonal_naive | 7.28% | 7.28% |

## 2. Christmas 2026 outlook (December 2026 vs December 2025, value index)

| Sector | Forecast change | Calibrated 95% range* | Next 12 months vs last 12 |
|---|---:|---|---:|
| Pharmacy & cosmetics | +8.4% | +3.2% to +13.5% | +6.4% |
| Automotive fuel | +7.3% | -1.2% to +15.9% | +4.8% |
| All retail (excl. motor) | +5.3% | +3.2% to +7.3% | +4.5% |
| Food | +3.3% | +0.1% to +6.4% | +3.7% |
| Department stores | +0.7% | -5.4% to +6.8% | +1.6% |
| Clothing & footwear | +0.0% | -7.4% to +7.4% | +0.0% |
| Electrical goods | +0.0% | -6.3% to +6.3% | +0.0% |
| Bars | -0.6% | -5.9% to +4.7% | +0.0% |

*Range = 95th percentile of the model's real 2-month-ahead errors in the back-test (18 origins), because the textbook intervals proved too wide (coverage near 100%). 0.0% means 'same as last December' won the back-test for that sector: no model beat it.


## 3. Months the data surprised the model

1-month-ahead actuals outside the best model's 95% interval during the back-test:

| Sector | Month | Actual | Expected | Gap |
|---|---|---:|---:|---:|
| Clothing & footwear | Jun 2026 | 155.0 | 143.6 | +7.9% |
| Pharmacy & cosmetics | Apr 2026 | 103.4 | 94.7 | +9.2% |
| Automotive fuel | Mar 2026 | 132.8 | 121.1 | +9.7% |

![forecast](forecast_chart.png)

## Limits

- Value index, not volume: part of any growth is price inflation.
- Only ~5 years of post-lockdown data; one unusual December can move the seasonal pattern.
- Intervals use simple widening rules for ETS and seasonal-naive; coverage above shows how well they held.