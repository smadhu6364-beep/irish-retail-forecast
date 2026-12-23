"""Run all sectors: back-test -> pick best model -> 12-month forecast ->
flag anomalies -> Christmas 2026 outlook -> report + chart."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from fetch import load, SECTORS
from models import MODELS
from backtest import rolling_backtest, summarise, held_out

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
TRAIN_START = "2022-01-01"   # skip 2021 lockdown months (shops and bars closed)
H = 12


def series(df, code):
    y = df[df.sector_code == code].set_index("month")["index"].asfreq("MS")
    return y[y.index >= TRAIN_START]


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    last = df["month"].max()
    rows, fcs, anomalies, bts = [], [], [], []
    for code, name in SECTORS.items():
        y = series(df, code)
        bt = rolling_backtest(y)
        bt["sector"] = name
        bts.append(bt)
        s = summarise(bt)
        best = s.index[0]
        ho = held_out(bt)
        fc = MODELS[best](y, H)
        fc["sector"], fc["model"] = name, best
        fcs.append(fc)
        one = bt[(bt.model == best) & (bt.h == 1) & (~bt.inside)]
        for _, r in one.iterrows():
            anomalies.append({"sector": name, "month": r.target.strftime("%b %Y"),
                              "actual": round(r.actual, 1), "expected": round(r.forecast, 1),
                              "gap_pct": round((r.actual / r.forecast - 1) * 100, 1)})
        dec25 = y.loc["2025-12-01"]
        dec26 = fc.loc["2026-12-01"].copy()
        # Calibrated range: Dec 2026 is 2 months ahead of the last data point, so use the
        # 95th percentile of this model's real 2-month-ahead % errors in the back-test.
        h_dec = (dec26.name.year - y.index[-1].year) * 12 + dec26.name.month - y.index[-1].month
        q = bt[(bt.model == best) & (bt.h == h_dec)]["ape"].quantile(0.95) / 100
        dec26["lo"], dec26["hi"] = dec26.point * (1 - q), dec26.point * (1 + q)
        rows.append({"sector": name, "best_model": best,
                     "MASE": s.loc[best, "MASE"], "MAPE_%": s.loc[best, "MAPE"],
                     "naive_MAPE_%": s.loc["seasonal_naive", "MAPE"],
                     "coverage_%": s.loc[best, "coverage"],
                     "heldout_model": ho["chosen"], "heldout_MAPE_%": round(ho["MAPE"], 2),
                     "heldout_naive_MAPE_%": round(ho["naive_MAPE"], 2),
                     "dec26_vs_dec25_%": round((dec26.point / dec25 - 1) * 100, 1),
                     "dec26_lo_%": round((dec26.lo / dec25 - 1) * 100, 1),
                     "dec26_hi_%": round((dec26.hi / dec25 - 1) * 100, 1),
                     "nov26_oct27_vs_prior_%": round((fc.point.sum() / y.iloc[-12:].sum() - 1) * 100, 1)})
    summ = pd.DataFrame(rows)
    fc_all = pd.concat(fcs).rename_axis("month").reset_index()
    bt_all = pd.concat(bts)
    an = pd.DataFrame(anomalies)
    summ.to_csv(OUT / "sector_summary.csv", index=False)
    fc_all.to_csv(OUT / "forecast_12m.csv", index=False)
    bt_all.to_csv(OUT / "backtest.csv", index=False)
    an.to_csv(OUT / "anomalies.csv", index=False)

    # chart: small multiples, last 36 months actual + 12-month forecast band
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    for ax, (code, name) in zip(axes.flat, SECTORS.items()):
        y = series(df, code).iloc[-36:]
        f = fc_all[fc_all.sector == name].set_index("month")
        ax.plot(y.index, y.values, color="#1f4e79", lw=1.6, label="actual (CSO)")
        ax.plot([y.index[-1], *f.index], [y.values[-1], *f.point], color="#c0392b", lw=1.6, label="forecast")
        ax.fill_between(f.index, f.lo, f.hi, color="#c0392b", alpha=0.15, label="95% interval")
        ax.set_title(f"{name}  ({f.model.iloc[0]})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Irish retail sales value index (2021=100): actual to {last:%b %Y}, forecast to {fc_all.month.max():%b %Y}", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "forecast_chart.png", dpi=130)

    best_all = summ.sort_values("dec26_vs_dec25_%", ascending=False)
    L = ["# Irish retail sales forecast (CSO RSM08)", "",
         f"Real CSO data to **{last:%B %Y}**, 8 sectors. Training from Jan 2022 (2021 lockdown months excluded).", "",
         "## 1. How good is each forecast? (18-month rolling back-test, 1-3 months ahead)", "",
         "**In-sample selection:** the best model is picked on all 18 origins and scored on the same 18, "
         "so these MAPEs flatter the winner a little.", "",
         "| Sector | Best model | MAPE (in-sample) | Seasonal-naive MAPE | MASE | 95% interval coverage |", "|---|---|---:|---:|---:|---:|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.sector} | {r.best_model} | {r['MAPE_%']}% | {r['naive_MAPE_%']}% | {r.MASE} | {r['coverage_%']}% |")
    L += ["", "### 1b. Held-out check (no selection bias)", "",
          "Model chosen on the first 12 origins (using only months published before the hold-out starts), "
          "then scored on the last 6 origins only.", "",
          "| Sector | Model chosen on first 12 | Held-out MAPE (last 6) | Seasonal-naive MAPE (last 6) |", "|---|---|---:|---:|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.sector} | {r.heldout_model} | {r['heldout_MAPE_%']}% | {r['heldout_naive_MAPE_%']}% |")
    L += ["", "## 2. Christmas 2026 outlook (December 2026 vs December 2025, value index)", "",
          "| Sector | Forecast change | Calibrated 95% range* | Next 12 months vs last 12 |", "|---|---:|---|---:|"]
    for _, r in best_all.iterrows():
        L.append(f"| {r.sector} | {r['dec26_vs_dec25_%']:+.1f}% | {r['dec26_lo_%']:+.1f}% to {r['dec26_hi_%']:+.1f}% | {r['nov26_oct27_vs_prior_%']:+.1f}% |")
    L += ["", "*Range = 95th percentile of the model's real 2-month-ahead errors in the back-test (18 origins), "
          "because the textbook intervals proved too wide (coverage near 100%). "
          "0.0% means 'same as last December' won the back-test for that sector: no model beat it.", ""]
    L += ["", "## 3. Months the data surprised the model", "",
          "1-month-ahead actuals outside the best model's 95% interval during the back-test:", ""]
    if len(an):
        L += ["| Sector | Month | Actual | Expected | Gap |", "|---|---|---:|---:|---:|"]
        L += [f"| {a.sector} | {a.month} | {a.actual} | {a.expected} | {a.gap_pct:+.1f}% |" for a in an.itertuples()]
    else:
        L.append("- None: every 1-month-ahead actual fell inside the interval.")
    L += ["", "![forecast](forecast_chart.png)", "",
          "## Limits", "",
          "- Value index, not volume: part of any growth is price inflation.",
          "- Only ~5 years of post-lockdown data; one unusual December can move the seasonal pattern.",
          "- Intervals use simple widening rules for ETS and seasonal-naive; coverage above shows how well they held."]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
