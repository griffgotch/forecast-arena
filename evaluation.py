"""
evaluation.py
Turn Nixtla cross_validation output into a leaderboard: metrics per model per back-test window,
averaged over the windows and ranked.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

ID_COLS = ['unique_id', 'ds', 'cutoff', 'y']

METRIC_HELP = {
    'MAE': "Average miss, in the same units as your data. 'Off by 12 on average.'",
    'RMSE': "Like MAE but big misses count extra. If RMSE is much bigger than MAE, the model has a few bad misses.",
    'MAPE': "Average miss as a % of the actual value. Breaks when actuals are near zero.",
    'sMAPE': "A symmetric % error (0-200%). Safer than MAPE when values get small.",
    'MASE': "Error scaled by how much a 'same as last season' guess missed in the training data. Good for comparing models with each other: lower is better.",
}


def model_columns(cv: pd.DataFrame) -> List[str]:
    """Forecast columns in a cross_validation frame (not ids, not interval bounds)."""
    return [c for c in cv.columns if c not in ID_COLS and '-lo-' not in c and '-hi-' not in c and c != 'index']


def merge_cv(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Join the cross_validation frames from the three libraries into one wide frame."""
    frames = [f for f in frames if f is not None and len(f)]
    out = frames[0].copy()
    for f in frames[1:]:
        out = out.merge(f.drop(columns='y'), on=['unique_id', 'ds', 'cutoff'], how='inner')
    return out.sort_values(['cutoff', 'ds']).reset_index(drop=True)


def _metrics(y: np.ndarray, p: np.ndarray, scale: float) -> Dict[str, float]:
    e = y - p
    nz = y != 0
    denom = np.abs(y) + np.abs(p)
    return {
        'MAE': np.mean(np.abs(e)),
        'RMSE': np.sqrt(np.mean(e ** 2)),
        'MAPE': np.mean(np.abs(e[nz] / y[nz])) * 100 if nz.any() else np.nan,
        'sMAPE': np.mean(np.where(denom == 0, 0, 2 * np.abs(e) / np.where(denom == 0, 1, denom))) * 100,
        'MASE': np.mean(np.abs(e)) / scale if scale and scale > 0 else np.nan,
    }


def per_window_metrics(cv: pd.DataFrame, history: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """One row per (model, window) with MAE, RMSE, MAPE, sMAPE and MASE.

    MASE's scale is the in-sample seasonal-naive error on the data before each window's cutoff,
    so it never peeks at the test window.
    """
    rows = []
    for cutoff, win in cv.groupby('cutoff'):
        train_y = history.loc[history['ds'] <= cutoff, 'y'].to_numpy()
        m = season_length if len(train_y) > season_length else 1
        scale = np.mean(np.abs(train_y[m:] - train_y[:-m])) if len(train_y) > m else np.nan
        for model in model_columns(cv):
            rows.append({'Model': model, 'cutoff': cutoff,
                         **_metrics(win['y'].to_numpy(), win[model].to_numpy(), scale)})
    return pd.DataFrame(rows)


def leaderboard(window_metrics: pd.DataFrame, rank_by: str = 'RMSE') -> pd.DataFrame:
    """Average each metric over the windows and rank the models (1 = best)."""
    lb = window_metrics.drop(columns='cutoff').groupby('Model').mean()
    lb['Windows won'] = (window_metrics.loc[window_metrics.groupby('cutoff')[rank_by].idxmin(), 'Model']
                         .value_counts().reindex(lb.index, fill_value=0))
    lb = lb.sort_values(rank_by)
    lb.insert(0, 'Rank', range(1, len(lb) + 1))
    return lb.reset_index()


def interval_coverage(cv: pd.DataFrame, levels: List[int]) -> pd.DataFrame:
    """For models with prediction intervals: how often the actual landed inside each band."""
    rows = []
    for model in model_columns(cv):
        row = {'Model': model}
        for lv in levels:
            lo, hi = f'{model}-lo-{lv}', f'{model}-hi-{lv}'
            if lo in cv and hi in cv:
                row[f'{lv}% band: actual inside'] = ((cv['y'] >= cv[lo]) & (cv['y'] <= cv[hi])).mean() * 100
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


def plain_summary(lb: pd.DataFrame, rank_by: str, benchmark: str = 'SeasonalNaive') -> str:
    """A few sentences a non-technical reader can follow."""
    best = lb.iloc[0]
    txt = (f"**{best['Model']}** was the most accurate model, missing by about "
           f"**{best['MAE']:,.2f}** on average (MAE) across the back-test windows, "
           f"and it won {int(best['Windows won'])} of the windows on {rank_by}.")
    if benchmark in set(lb['Model']):
        b = lb.set_index('Model').loc[benchmark]
        gain = (1 - best[rank_by] / b[rank_by]) * 100 if b[rank_by] else 0
        if best['Model'] == benchmark:
            txt += f" Nothing beat the simple {benchmark} benchmark, so the fancier models aren't earning their keep here."
        elif gain < 3:
            txt += (f" But it's only **{gain:.1f}% better** than the simple {benchmark} benchmark ('same as last season'), "
                    "so it's basically a tie: the pattern repeats so cleanly that last season is already a great guess.")
        else:
            txt += f" That's **{gain:.0f}% better** than the simple {benchmark} benchmark ('same as last season')."
    elif 'MASE' in best and pd.notna(best['MASE']):
        txt += (" Its MASE is below 1, so it beats a seasonal-naive guess." if best['MASE'] < 1
                else " Its MASE is above 1, so a seasonal-naive guess would have done about as well or better.")
    return txt


def _num(x: float) -> str:
    """Readable number at any scale: 5.99 million, 19,427, 33.1, 0.00213."""
    a = abs(x)
    if a >= 1e9:
        return f'{x / 1e9:,.2f} billion'
    if a >= 1e6:
        return f'{x / 1e6:,.2f} million'
    if a >= 100:
        return f'{x:,.0f}'
    if a >= 1:
        return f'{x:,.1f}'
    return f'{x:.3g}'


def _when(ts, freq: str) -> str:
    """'in January 2027', 'in Q2 2027', 'in 2027' or 'on Jan 9, 2027'."""
    ts = pd.Timestamp(ts)
    if freq in ('MS', 'ME'):
        return f"in {ts.strftime('%B %Y')}"
    if freq in ('QS', 'QE'):
        return f'in Q{ts.quarter} {ts.year}'
    if freq in ('YS', 'YE'):
        return f'in {ts.year}'
    if freq == 'h':
        return f"at {ts.strftime('%b %d, %Y %H:%M')}"
    return f"on {ts.strftime('%b')} {ts.day}, {ts.year}"


def _season_offset(freq: str, season_length: int):
    """How far back 'the same time last season' is, as a date offset (None if unknown)."""
    return {'MS': pd.DateOffset(months=season_length), 'ME': pd.offsets.MonthEnd(season_length),
            'QS': pd.DateOffset(months=3 * season_length), 'QE': pd.offsets.QuarterEnd(season_length),
            'W': pd.DateOffset(weeks=season_length), 'D': pd.DateOffset(days=season_length),
            'h': pd.DateOffset(hours=season_length)}.get(freq)


def future_summary(fut: pd.DataFrame, top: List[str], history: pd.DataFrame, freq: str,
                   season_length: int, backtest_mae: float) -> List[str]:
    """Plain-English bullets on what the best model expects: shape, direction, agreement, uncertainty.

    Works on any scale or sign: numbers are formatted by size, and changes are measured against
    the size of the old level, so negative series read the right way round.
    """
    best = top[0]
    f = fut[['ds', best]].rename(columns={best: 'y'})
    hist = history.set_index('ds')['y']
    scale = max(hist.std(), abs(hist).mean() * 0.01, 1e-12)  # typical size of a move in this series
    peak, low = f.loc[f['y'].idxmax()], f.loc[f['y'].idxmin()]

    if peak['y'] - low['y'] < 0.1 * scale:
        out = [f"**Shape:** basically **flat**, staying around **{_num(f['y'].mean())}** the whole time."]
    else:
        out = [f"**Peak:** about **{_num(peak['y'])}** {_when(peak['ds'], freq)}. "
               f"**Low point:** about **{_num(low['y'])}** {_when(low['ds'], freq)}."]

    # Compare with the same stretch one season earlier, or with the most recent stretch if that isn't available
    off = _season_offset(freq, season_length) if season_length > 1 else None
    prior = hist.reindex(f['ds'] - off) if off is not None else pd.Series(dtype=float)
    if prior.notna().mean() >= 0.8:
        base, label = prior.mean(), 'the same stretch one season earlier'
    else:
        base, label = hist.tail(len(f)).mean(), f'the last {len(f)} periods'
    new = f['y'].mean()
    both = f'(average {_num(new)} vs {_num(base)})'
    if abs(new - base) < 0.05 * scale or abs(base) < 1e-12:
        out.append(f'**Overall level:** about the **same** as {label} {both}.')
    else:
        change = (new - base) / abs(base) * 100
        word = 'higher' if change > 0 else 'lower'
        amount = f'{abs(change):.0f}%' if abs(change) < 1000 else 'much'
        out.append(f'**Overall level:** about **{amount} {word}** than {label} {both}.')

    others = [m for m in top if m in fut]
    if len(others) > 1:  # do the top models tell the same story? (gap measured against the series' typical move)
        gap = (fut[others].max(axis=1) - fut[others].min(axis=1)).mean()
        rel = gap / scale
        verdict = ('**agree closely**, which makes the forecast more trustworthy' if rel < 0.25 else
                   '**roughly agree**' if rel < 0.6 else
                   '**disagree quite a bit**, so treat the exact numbers with caution')
        out.append(f'**Model agreement:** the top {len(others)} models {verdict} '
                   f'(on average they are {_num(gap)} apart).')

    band = next((m for m in top if f'{m}-lo-95' in fut), None)
    if band:
        i = fut[band].idxmax()
        out.append(f"**Range at {band}'s peak:** its 95% band says it could land anywhere from "
                   f"**{_num(fut.loc[i, f'{band}-lo-95'])}** to **{_num(fut.loc[i, f'{band}-hi-95'])}**.")
    out.append(f'**How much to trust it:** in the back-tests, {best} missed by about **{_num(backtest_mae)}** on average, '
               f'so expect each period to land within roughly ±{_num(backtest_mae)} of the forecast.')
    return out
