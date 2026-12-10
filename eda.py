"""
eda.py
Exploratory plots and tests: decomposition, ACF/PACF, and ADF/KPSS stationarity tests
with a plain-language verdict.
"""

import warnings
from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def decomposition_plot(df: pd.DataFrame, season_length: int) -> go.Figure:
    """Split the series into trend, seasonal and leftover (residual) parts."""
    s = df.set_index('ds')['y']
    model = 'multiplicative' if (s > 0).all() and _seasonal_swing_grows(s, season_length) else 'additive'
    dec = seasonal_decompose(s, model=model, period=season_length)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=['Observed', 'Trend', 'Seasonal', 'Residual'])
    for i, part in enumerate([dec.observed, dec.trend, dec.seasonal, dec.resid], start=1):
        fig.add_trace(go.Scatter(x=part.index, y=part.values, mode='lines', showlegend=False), row=i, col=1)
    fig.update_layout(height=650, template='plotly_white', title=f'{model.title()} decomposition',
                      margin=dict(t=60, b=20))
    return fig


def _seasonal_swing_grows(s: pd.Series, m: int) -> bool:
    """True if the seasonal ups and downs get bigger as the level rises (then multiplicative fits)."""
    n = len(s) // m
    if n < 2:
        return False
    chunks = [s.iloc[i * m:(i + 1) * m] for i in range(n)]
    ranges, levels = [c.max() - c.min() for c in chunks], [c.mean() for c in chunks]
    return np.corrcoef(levels, ranges)[0, 1] > 0.7


def acf_pacf_plot(y: pd.Series, lags: int, diff: int = 0) -> go.Figure:
    """ACF and PACF bars with the 95% significance band."""
    s = y.diff(diff).dropna() if diff else y
    lags = min(lags, len(s) // 2 - 1)
    a, p = acf(s, nlags=lags), pacf(s, nlags=lags)
    band = 1.96 / np.sqrt(len(s))
    fig = make_subplots(rows=1, cols=2, subplot_titles=['ACF', 'PACF'])
    for col, vals in [(1, a), (2, p)]:
        fig.add_trace(go.Bar(x=list(range(len(vals))), y=vals, showlegend=False, marker_color='#4C78A8'), row=1, col=col)
        for b in (band, -band):
            fig.add_hline(y=b, line_dash='dash', line_color='#E45756', row=1, col=col)
    fig.update_layout(height=320, template='plotly_white', margin=dict(t=40, b=20),
                      title='After differencing once' if diff else None)
    return fig


def stationarity_tests(y: pd.Series) -> Dict[str, object]:
    """Run ADF and KPSS and say in plain words what they mean together."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        adf_p = adfuller(y.dropna(), autolag='AIC')[1]
        kpss_p = kpss(y.dropna(), regression='c', nlags='auto')[1]
    adf_ok, kpss_ok = adf_p < 0.05, kpss_p >= 0.05
    if adf_ok and kpss_ok:
        verdict = "Both tests agree: the series is **stationary** (it wanders around a steady level). Models can use it as is."
    elif not adf_ok and not kpss_ok:
        verdict = ("Both tests agree: the series is **not stationary** (it trends or drifts). "
                   "AutoARIMA will difference it for you; for the ML models, try the differencing option.")
    else:
        verdict = ("The tests disagree, which usually means the series is close to the line "
                   "(for example a trend with steady noise around it). Differencing once is a safe choice.")
    return {'ADF p-value': adf_p, 'KPSS p-value': kpss_p, 'verdict': verdict}
