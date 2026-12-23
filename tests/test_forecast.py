import numpy as np
import pandas as pd
import pytest
from fetch import parse_jsonstat, load, SECTORS
from models import seasonal_naive, ets, sarima, ensemble
from backtest import rolling_backtest, summarise, mase_scale, held_out


def synth(n=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    season = 1 + 0.25 * np.sin(2 * np.pi * t / 12) + 0.4 * (t % 12 == 11)  # December spike
    y = 100 * (1 + 0.003 * t) * season * (1 + rng.normal(0, 0.01, n))
    return pd.Series(y, index=pd.date_range("2022-01-01", periods=n, freq="MS"))


def test_jsonstat_parser_orders_dimensions():
    d = {"id": ["A", "B"], "size": [2, 2],
         "dimension": {"A": {"category": {"index": {"a1": 0, "a2": 1}}},
                       "B": {"category": {"index": ["b1", "b2"]}}},
         "value": [1, 2, 3, 4]}
    df = parse_jsonstat(d)
    assert df.loc[(df.A == "a2") & (df.B == "b1"), "value"].item() == 3


def test_cached_cso_data_is_complete():
    df = load()
    assert set(df.sector_code) == set(SECTORS)
    assert df["index"].notna().all()
    assert df.groupby("sector_code")["month"].apply(lambda m: m.diff().dropna().dt.days.between(28, 31).all()).all()


def test_seasonal_naive_repeats_last_year():
    y = synth()
    fc = seasonal_naive(y, 12)
    assert np.allclose(fc["point"].values, y.iloc[-12:].values)
    assert (fc["lo"] < fc["point"]).all() and (fc["hi"] > fc["point"]).all()


@pytest.mark.parametrize("model", [ets, sarima, ensemble])
def test_models_return_sane_forecasts(model):
    y = synth()
    fc = model(y, 12)
    assert len(fc) == 12 and fc.index[0] == pd.Timestamp("2027-01-01")
    assert fc["point"].between(y.min() * 0.7, y.max() * 1.3).all()
    assert (fc["lo"] <= fc["point"]).all() and (fc["point"] <= fc["hi"]).all()


def test_sarima_catches_the_december_spike():
    y = synth()
    fc = sarima(y, 12)
    assert fc["point"].idxmax().month == 12


def test_backtest_never_peeks_at_the_future():
    y = synth()
    bt = rolling_backtest(y, origins=4, horizon=3, models={"seasonal_naive": seasonal_naive})
    assert (bt["target"] > bt["origin"]).all()
    assert len(bt) == 4 * 3


def test_mase_of_seasonal_naive_on_pure_seasonality_is_zero():
    t = np.arange(48)
    y = pd.Series(100 + 10 * np.sin(2 * np.pi * t / 12), index=pd.date_range("2022-01-01", periods=48, freq="MS"))
    bt = rolling_backtest(y, origins=6, horizon=2, models={"seasonal_naive": seasonal_naive})
    assert summarise(bt).loc["seasonal_naive", "MAPE"] == pytest.approx(0, abs=1e-9)


def test_mase_scale_uses_seasonal_differences():
    y = synth()
    assert mase_scale(y) == pytest.approx(np.mean(np.abs(y.diff(12).dropna())))


def test_held_out_selection_never_sees_held_out_period():
    y = synth()
    bt = rolling_backtest(y, origins=18, horizon=3, models={"seasonal_naive": seasonal_naive, "ets": ets})
    ho = held_out(bt, n_select=12)
    assert ho["n_select_origins"] == 12 and ho["n_test_origins"] == 6
    assert ho["n_test"] == 6 * 3
    assert ho["chosen"] in {"seasonal_naive", "ets"}


def test_held_out_ignores_held_out_errors_when_choosing():
    # model "a" is perfect on early origins and terrible later; "b" the reverse.
    origins = pd.date_range("2024-01-01", periods=18, freq="MS")
    rows = []
    for i, o in enumerate(origins):
        t = o + pd.offsets.MonthBegin(1)
        for m, err in (("a", 0.0 if i < 12 else 50.0), ("b", 5.0 if i < 12 else 0.0),
                       ("seasonal_naive", 10.0)):
            rows.append({"origin": o, "target": t, "h": 1, "model": m, "actual": 100.0,
                         "forecast": 100 + err, "abs_err": err, "ape": err,
                         "scaled_err": err, "inside": True})
    ho = held_out(pd.DataFrame(rows), n_select=12)
    assert ho["chosen"] == "a"
    assert ho["MAPE"] == pytest.approx(50.0)
    assert ho["naive_MAPE"] == pytest.approx(10.0)
