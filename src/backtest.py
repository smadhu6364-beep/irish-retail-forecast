"""Rolling-origin back-test: stand at each of the last N month-ends, forecast
1-3 months ahead using only data known then, and score against what the CSO
later published.

MASE < 1 means better than the seasonal-naive benchmark's in-sample error.
Coverage = share of actuals inside the 95% interval (should be near 95%).
"""
import numpy as np
import pandas as pd
from models import MODELS


def mase_scale(train: pd.Series) -> float:
    return float(np.mean(np.abs(train.diff(12).dropna())))


def rolling_backtest(y: pd.Series, origins: int = 18, horizon: int = 3, models=MODELS) -> pd.DataFrame:
    rows = []
    n = len(y)
    for o in range(n - origins - horizon + 1, n - horizon + 1):
        train, test = y.iloc[:o], y.iloc[o:o + horizon]
        scale = mase_scale(train)
        for name, f in models.items():
            fc = f(train, horizon)
            for i, (t, actual) in enumerate(test.items()):
                p = fc.loc[t]
                rows.append({"origin": train.index[-1], "target": t, "h": i + 1, "model": name,
                             "actual": actual, "forecast": p["point"],
                             "abs_err": abs(actual - p["point"]),
                             "ape": abs(actual - p["point"]) / actual * 100,
                             "scaled_err": abs(actual - p["point"]) / scale,
                             "inside": bool(p["lo"] <= actual <= p["hi"])})
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    return (bt.groupby("model")
              .agg(MASE=("scaled_err", "mean"), MAPE=("ape", "mean"), coverage=("inside", "mean"), n=("ape", "size"))
              .assign(coverage=lambda d: (d.coverage * 100).round(1), MASE=lambda d: d.MASE.round(3),
                      MAPE=lambda d: d.MAPE.round(2))
              .sort_values("MASE"))


def held_out(bt: pd.DataFrame, n_select: int = 12, benchmark: str = "seasonal_naive") -> dict:
    """Pick the model on the earlier origins, score it only on the later ones.

    The full back-test picks the winner and reports its error on the same 18
    origins, which flatters the winner (selection bias). Here:
      - selection set: the first `n_select` origins, and only forecasts whose
        target month was already published by the first held-out origin
        (so nothing from the held-out period leaks into the choice);
      - held-out set: the remaining origins (default last 6), scored as normal.
    """
    origins = sorted(bt["origin"].unique())
    cut = origins[n_select]                       # first held-out origin
    sel = bt[(bt["origin"] < cut) & (bt["target"] <= cut)]
    test = bt[bt["origin"] >= cut]
    chosen = summarise(sel).index[0]
    hs = summarise(test)
    return {"chosen": chosen, "MAPE": float(hs.loc[chosen, "MAPE"]),
            "MASE": float(hs.loc[chosen, "MASE"]),
            "naive_MAPE": float(hs.loc[benchmark, "MAPE"]),
            "n_select_origins": int(sel["origin"].nunique()),
            "n_test_origins": int(test["origin"].nunique()), "n_test": int(len(test[test.model == chosen]))}
