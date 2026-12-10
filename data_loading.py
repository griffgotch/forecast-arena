"""
data_loading.py
Read a CSV, find usable date and number columns, and turn the user's choice into Nixtla's
long format (unique_id, ds, y). Every check raises DataError with a message a non-coder can act on.
"""

import io
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


class DataError(ValueError):
    """A problem with the user's data, worded so the app can show it as is."""


# pandas frequency code -> (label, default season length)
FREQ_INFO = {
    'h': ('Hourly', 24), 'D': ('Daily', 7), 'W': ('Weekly', 52), 'MS': ('Monthly (start)', 12),
    'ME': ('Monthly (end)', 12), 'QS': ('Quarterly (start)', 4), 'QE': ('Quarterly (end)', 4),
    'YS': ('Yearly (start)', 1), 'YE': ('Yearly (end)', 1),
}


def read_csv(file) -> pd.DataFrame:
    """Read an uploaded CSV, failing with a clear message if it is empty or not a table."""
    try:
        raw = file.getvalue() if hasattr(file, 'getvalue') else file.read()
        if not raw or not raw.strip():
            raise DataError("The file is empty.")
        text = raw.decode('utf-8-sig')
        # Skip title lines before the table (Google Trends starts with "Category: All categories" and a blank line)
        lines = text.splitlines()
        start = next((i for i, l in enumerate(lines) if any(d in l for d in ',;\t')), 0)
        df = pd.read_csv(io.StringIO('\n'.join(lines[start:])), sep=None, engine='python')  # sep=None sniffs , ; or tab
    except DataError:
        raise
    except UnicodeDecodeError:
        raise DataError("This doesn't look like a text CSV file (it may be an Excel file renamed to .csv).")
    except Exception as e:
        raise DataError(f"Couldn't read this file as a CSV: {e}")
    if df.shape[1] < 2:
        raise DataError("The CSV needs at least two columns: a date column and a number column.")
    if len(df) == 0:
        raise DataError("The CSV has column names but no rows.")
    return df


def date_columns(df: pd.DataFrame) -> List[str]:
    """Columns where at least 70% of values parse as dates (plain numbers don't count)."""
    out = []
    for c in df.columns:
        s = df[c].dropna()
        if s.empty or pd.api.types.is_numeric_dtype(s):
            continue
        parsed = pd.to_datetime(s.astype(str), errors='coerce', format='mixed')
        if parsed.notna().mean() >= 0.7:
            out.append(c)
    return out


def numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Columns where at least 90% of values are numbers (commas and $ signs are stripped first)."""
    out = []
    for c in df.columns:
        if exclude and c in exclude:
            continue
        s = _to_number(df[c]).dropna()
        if len(s) and len(s) >= 0.9 * df[c].notna().sum():
            out.append(c)
    return out


def _to_number(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    s = s.astype(str).str.strip().replace({'<1': '0'})  # Google Trends writes "<1" for tiny values
    return pd.to_numeric(s.str.replace(r'[,$%\s]', '', regex=True), errors='coerce')


def prepare_series(df: pd.DataFrame, date_col: str, target_col: str, fill: str = 'interpolate') -> Tuple[pd.DataFrame, List[str]]:
    """Return (series in unique_id/ds/y format, list of notes about what was cleaned).

    fill: 'interpolate' (straight line between neighbours), 'ffill' (carry last value) or 'drop'.
    """
    notes = []
    ds = pd.to_datetime(df[date_col].astype(str), errors='coerce', format='mixed')
    y = _to_number(df[target_col])
    if y.notna().sum() == 0:
        raise DataError(f"'{target_col}' has no numbers in it. Pick a numeric column as the target.")
    if ds.notna().sum() == 0:
        raise DataError(f"'{date_col}' doesn't contain dates. Pick a column like 2024-01-31 or 01/31/2024.")

    out = pd.DataFrame({'ds': ds, 'y': y})
    bad_dates = out['ds'].isna().sum()
    if bad_dates:
        notes.append(f"Dropped {bad_dates} rows whose date couldn't be read.")
        out = out.dropna(subset=['ds'])

    if out['ds'].duplicated().any():
        n = out['ds'].duplicated().sum()
        out = out.groupby('ds', as_index=False)['y'].mean()
        notes.append(f"Found {n} repeated dates; averaged them into one value per date.")

    out = out.sort_values('ds').reset_index(drop=True)

    freq = infer_freq(out['ds'])
    if freq:  # put missing dates back in so the series has no gaps (Nixtla needs a regular grid)
        full = pd.date_range(out['ds'].min(), out['ds'].max(), freq=freq)
        if len(full) > len(out) and len(full) < 3 * len(out):
            notes.append(f"Added {len(full) - len(out)} missing dates to make the series regular.")
            out = out.set_index('ds').reindex(full).rename_axis('ds').reset_index()

    n_missing = out['y'].isna().sum()
    if n_missing:
        if fill == 'interpolate':
            out['y'] = out['y'].interpolate(limit_direction='both')
        elif fill == 'ffill':
            out['y'] = out['y'].ffill().bfill()
        else:
            out = out.dropna(subset=['y'])
        notes.append(f"Handled {n_missing} missing values ({fill}).")

    out.insert(0, 'unique_id', 'series_1')
    return out.reset_index(drop=True), notes


def infer_freq(ds: pd.Series) -> Optional[str]:
    """Best guess at the frequency code from the dates, or None."""
    ds = pd.Series(pd.DatetimeIndex(ds).sort_values().unique())
    if len(ds) < 3:
        return None
    f = pd.infer_freq(ds)
    if f is None:  # a few gaps break infer_freq; fall back to the most common step
        step = ds.diff().mode().iloc[0]
        days = step / pd.Timedelta(days=1)
        if days < 1:
            return 'h'
        for lo, hi, code in [(1, 1, 'D'), (7, 7, 'W'), (28, 31, 'MS'), (89, 92, 'QS'), (365, 366, 'YS')]:
            if lo <= days <= hi:
                if code in ('MS', 'QS', 'YS') and ds.dt.is_month_end.mean() > 0.8:
                    code = code.replace('S', 'E')
                return code
        return None
    f = f.upper() if f.lower() in ('h',) else f
    for code in FREQ_INFO:  # normalise e.g. 'W-SUN' -> 'W', 'M' -> 'ME'
        if f == code or f.split('-')[0] == code:
            return code
    return {'M': 'ME', 'Q': 'QE', 'A': 'YE', 'Y': 'YE', 'H': 'h'}.get(f.split('-')[0], f)


def check_enough_rows(n_rows: int, h: int, n_windows: int, step_size: int, min_train: int) -> None:
    """Raise DataError if the back-test windows plus a minimum training set don't fit in the data."""
    needed = h + step_size * (n_windows - 1) + min_train
    if n_rows < needed:
        raise DataError(
            f"Not enough data: you have {n_rows} rows, but a horizon of {h} with {n_windows} back-test windows "
            f"needs at least {needed} (about {min_train} to train on before the first window). "
            f"Try a shorter horizon or fewer windows."
        )
