"""Three forecasting methods plus an average of them.

Each takes a monthly pd.Series (DatetimeIndex, freq MS) and returns a
DataFrame with point forecast and a 95% interval for h months ahead.
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

Z95 = 1.96


def _future_index(y, h):
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")


def seasonal_naive(y: pd.Series, h: int) -> pd.DataFrame:
    """Same month last year. The benchmark every other method must beat."""
    idx = _future_index(y, h)
    point = np.array([y.iloc[-12 + (i % 12)] for i in range(h)])
    resid = (y - y.shift(12)).dropna()
    sd = resid.std(ddof=1)
    k = np.floor(np.arange(h) / 12) + 1          # interval widens each extra year
    w = Z95 * sd * np.sqrt(k)
    return pd.DataFrame({"point": point, "lo": point - w, "hi": point + w}, index=idx)


def ets(y: pd.Series, h: int) -> pd.DataFrame:
    """Holt-Winters: damped additive trend, multiplicative seasonality."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="mul",
                                   seasonal_periods=12, initialization_method="estimated").fit()
    idx = _future_index(y, h)
    point = np.asarray(fit.forecast(h))
    sd = np.std(fit.resid, ddof=1)
    w = Z95 * sd * np.sqrt(np.arange(1, h + 1))   # simple widening rule (documented approximation)
    return pd.DataFrame({"point": point, "lo": point - w, "hi": point + w}, index=idx)


def sarima(y: pd.Series, h: int) -> pd.DataFrame:
    """SARIMA(0,1,1)(0,1,1)12 on logs: the classic 'airline' model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(np.log(y), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    fc = fit.get_forecast(h)
    ci = fc.conf_int(alpha=0.05)
    idx = _future_index(y, h)
    return pd.DataFrame({"point": np.exp(np.asarray(fc.predicted_mean)),
                         "lo": np.exp(np.asarray(ci.iloc[:, 0])),
                         "hi": np.exp(np.asarray(ci.iloc[:, 1]))}, index=idx)


def ensemble(y: pd.Series, h: int) -> pd.DataFrame:
    parts = [seasonal_naive(y, h), ets(y, h), sarima(y, h)]
    return sum(parts) / len(parts)


MODELS = {"seasonal_naive": seasonal_naive, "ets": ets, "sarima": sarima, "ensemble": ensemble}
