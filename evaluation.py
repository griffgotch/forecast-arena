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
