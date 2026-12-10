"""
config.py
Save the sidebar settings to a JSON file and load them back.

Every saved setting is a Streamlit widget key, so loading a file just writes the values
into st.session_state before the widgets are drawn.
"""

import json
from datetime import datetime
from typing import Dict, List, MutableMapping, Tuple

SETTING_KEYS = [
    'data_source', 'sample_name', 'date_col', 'target_col', 'fill_method',
    'freq', 'season_length', 'horizon', 'n_windows', 'step_size',
    'sf_models', 'ml_models', 'nf_models', 'lags', 'difference',
    'input_size', 'max_steps', 'show_intervals', 'rank_by',
]


def to_json(state: MutableMapping) -> str:
    """The current settings as pretty JSON."""
    cfg = {k: state[k] for k in SETTING_KEYS if k in state}
    cfg['_saved_at'] = datetime.now().isoformat(timespec='seconds')
    return json.dumps(cfg, indent=2, default=str)


def load_json(raw: bytes, state: MutableMapping) -> Tuple[List[str], List[str]]:
    """Write saved settings into session state. Returns (loaded keys, skipped keys)."""
    try:
        cfg: Dict = json.loads(raw)
    except Exception:
        raise ValueError("That file isn't valid JSON. Save a configuration from this app first, then load it.")
    if not isinstance(cfg, dict):
        raise ValueError("That JSON isn't a settings file from this app.")
    loaded, skipped = [], []
    for k, v in cfg.items():
        if k in SETTING_KEYS:
            state[k] = v
            loaded.append(k)
        elif not k.startswith('_'):
            skipped.append(k)
    if not loaded:
        raise ValueError("No settings from this app were found in that file.")
    return loaded, skipped
