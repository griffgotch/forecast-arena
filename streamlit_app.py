"""
streamlit_app.py
The user interface. All forecasting lives in full_pipeline/ (one module per Nixtla library);
data checks in data_loading.py, metrics in evaluation.py, plots/tests in eda.py, settings in config.py.

Run locally:  streamlit run streamlit_app.py
"""

import logging
import sys
import time
import warnings
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / 'full_pipeline'))

import config
import eda
import evaluation as ev
from data_loading import FREQ_INFO, DataError, check_enough_rows, date_columns, infer_freq, numeric_columns, prepare_series, read_csv
from sample_data import DATASETS, get_sample_data

import df_statsforecast as sfm
import df_mlforecast as mlm

try:  # PyTorch is the one heavy dependency; the app still works without the networks
    import df_neuralforecast as nfm
    NF_OK, NF_ERR = True, ''
except Exception as e:
    NF_OK, NF_ERR = False, str(e)

warnings.filterwarnings('ignore')
for name in ('lightning', 'pytorch_lightning', 'lightning.pytorch', 'lightning_fabric'):
    logging.getLogger(name).setLevel(logging.ERROR)

st.set_page_config(page_title='Forecast Arena', layout='wide')

DOCS = {
    'StatsForecast': 'https://nixtlaverse.nixtla.io/statsforecast/index.html',
    'MLForecast': 'https://nixtlaverse.nixtla.io/mlforecast/index.html',
    'NeuralForecast': 'https://nixtlaverse.nixtla.io/neuralforecast/index.html',
}
SF_HELP = {'auto_arima': 'AutoARIMA: searches ARIMA orders for you', 'auto_ets': 'AutoETS: picks the best exponential smoothing',
           'seasonal_naive': 'SeasonalNaive: "same as last season" (the benchmark to beat)', 'naive': 'Naive: "same as last period"',
           'rw_drift': 'Random walk with drift: last value + average trend', 'arima': 'ARIMA(1,1,1): a fixed, simple ARIMA'}
ML_HELP = {'lightgbm': 'LightGBM: fast gradient boosting', 'xgboost': 'XGBoost: gradient boosting',
           'random_forest': 'Random forest: many averaged trees', 'linear': 'Linear regression on the lags', 'catboost': 'CatBoost'}
NF_HELP = {'mlp': 'MLP: plain feed-forward network', 'nhits': 'NHITS: multi-scale network, strong on seasonal data',
           'lstm': 'LSTM: recurrent network with memory', 'gru': 'GRU: lighter LSTM', 'rnn': 'RNN: simple recurrent network',
           'nbeats': 'NBEATS: trend + seasonality blocks', 'tcn': 'TCN: convolutional network'}
PALETTE = ['#E45756', '#4C78A8', '#54A24B', '#F58518', '#B279A2']


# ---------------------------------------------------------------- state helpers
def default(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


def reset_for_new_data(sig, freq, season, horizon):
    """New dataset: suggest frequency/season/horizon from the data and clear old results."""
    if st.session_state.get('data_sig') != sig:
        if not st.session_state.pop('_config_just_loaded', False):
            st.session_state.freq, st.session_state.season_length, st.session_state.horizon = freq, season, horizon
        st.session_state.data_sig = sig
        st.session_state.pop('results', None)
        st.session_state.pop('future', None)


# Streamlit forgets a widget's value on any run where the widget isn't drawn (e.g. while waiting for
# an upload). Re-saving each setting every run keeps the user's choices.
for k in config.SETTING_KEYS:
    if k in st.session_state:
        st.session_state[k] = st.session_state[k]

for k, v in {'data_source':'Sample dataset', 'fill_method': 'interpolate', 'n_windows': 4, 'step_size': 0,
             'sf_models': ['auto_arima', 'auto_ets', 'seasonal_naive'], 'ml_models': ['random_forest', 'lightgbm'],
             'nf_models': ['mlp', 'nhits'] if NF_OK else [], 'lags': '1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12', 'difference': False,
             'input_size': 24, 'max_steps': 500, 'show_intervals': True, 'rank_by': 'RMSE'}.items():
    default(k, v)


# ---------------------------------------------------------------- sidebar: data
sb = st.sidebar
sb.title('Forecast Arena')

# A settings file loaded at the bottom of the sidebar is applied here, before any widget is drawn
if '_pending_cfg' in st.session_state:
    try:
        loaded, skipped = config.load_json(st.session_state.pop('_pending_cfg'), st.session_state)
        st.session_state._config_just_loaded = True
        st.session_state._cfg_msg = ('success', f'Loaded {len(loaded)} settings.' + (f' Ignored: {", ".join(skipped)}' if skipped else ''))
    except ValueError as e:
        st.session_state._cfg_msg = ('error', str(e))

sb.subheader('Data')
source = sb.radio('Data source', ['Sample dataset', 'Upload CSV'], key='data_source', horizontal=True, label_visibility='collapsed')

data, notes, meta = None, [], {}
try:
    if source == 'Sample dataset':
        names = list(DATASETS)
        if st.session_state.get('sample_name') not in names:
            st.session_state.sample_name = names[0]
        name = sb.selectbox('Dataset', names, key='sample_name')
        raw, meta = get_sample_data(name)
        data = raw.assign(unique_id='series_1')[['unique_id', 'ds', 'y']]
        sb.caption(meta['description'])
        reset_for_new_data(name, meta['freq'] if meta['freq'] in FREQ_INFO else infer_freq(data['ds']),
                           meta['season_length'], meta['recommended_horizon'])
    else:
        up = sb.file_uploader('CSV file', type=['csv', 'txt'], help='One row per date: a date column and at least one number column.')
        if up is None:
            st.info('Upload a CSV in the sidebar, or switch to a sample dataset.')
            st.stop()
        df_raw = read_csv(up)
        dcols = date_columns(df_raw)
        if not dcols:
            raise DataError("I couldn't find a date column. One column needs dates like 2024-01-31, 01/31/2024 or Jan 2024.")
        ncols = numeric_columns(df_raw, exclude=dcols)
        if not ncols:
            raise DataError('No numeric column found to forecast. The target has to be numbers (commas and $ are fine).')
        if st.session_state.get('date_col') not in dcols:
            st.session_state.date_col = dcols[0]
        if st.session_state.get('target_col') not in ncols:
            st.session_state.target_col = ncols[0]
        date_col = sb.selectbox('Date column', dcols, key='date_col')
        target_col = sb.selectbox('Target (what to forecast)', ncols, key='target_col')
        sb.selectbox('Missing values', ['interpolate', 'ffill', 'drop'], key='fill_method',
                     help='interpolate = straight line between neighbours, ffill = repeat the last value, drop = remove the row')
        data, notes = prepare_series(df_raw, date_col, target_col, st.session_state.fill_method)
        f = infer_freq(data['ds']) or 'D'
        reset_for_new_data(f'{up.file_id}|{date_col}|{target_col}', f, FREQ_INFO.get(f, ('', 1))[1],
                           min(FREQ_INFO.get(f, ('', 12))[1], 12) or 6)
except DataError as e:
    st.error(f'**Problem with the data:** {e}')
    st.stop()

if len(data) < 10:
    st.error(f'Only {len(data)} usable rows. Forecasting needs a real history: aim for at least 30 rows.')
    st.stop()
if data['y'].std() == 0:
    st.error('Every value of the target is the same, so there is nothing to forecast. Pick another column.')
    st.stop()

# ---------------------------------------------------------------- sidebar: forecast settings
sb.subheader('Forecast')
max_h = max(1, len(data) // 3)
st.session_state.horizon = int(min(max(int(st.session_state.get('horizon') or 1), 1), max_h))
h = sb.number_input('Periods ahead to forecast', 1, max_h, key='horizon',
                    help='How far into the future each forecast goes, e.g. 12 = one year for monthly data.')

with sb.expander('Back-test settings'):
    freq_codes = list(FREQ_INFO)
    if st.session_state.get('freq') not in freq_codes:
        st.session_state.freq = 'D'
    freq = st.selectbox('Frequency', freq_codes, key='freq', format_func=lambda c: FREQ_INFO[c][0])
    st.session_state.season_length = int(min(max(int(st.session_state.get('season_length') or 1), 1), 400))
    season = st.number_input('Season length', 1, 400, key='season_length',
                             help='Periods in one cycle: 12 for monthly data with a yearly pattern, 7 for daily data with a weekly pattern.')
    st.session_state.n_windows = int(min(max(int(st.session_state.n_windows), 2), 10))
    n_windows = st.slider('Back-test windows', 2, 10, key='n_windows',
                          help='How many times to pretend we are in the past and forecast forward. More windows = a fairer test, slower run.')
    if not 1 <= int(st.session_state.step_size or 0) <= 2 * int(h):
        st.session_state.step_size = int(h)
    step = st.number_input('Step between windows', 1, int(h) * 2, key='step_size',
                           help='How far the "pretend today" moves forward between windows. Equal to the horizon = windows do not overlap.')

# ---------------------------------------------------------------- sidebar: models
ml_options = mlm.available_models()
st.session_state.ml_models = [m for m in st.session_state.ml_models if m in ml_options]
n_chosen = len(st.session_state.sf_models) + len(st.session_state.ml_models) + len(st.session_state.nf_models)
with sb.expander(f'Models ({n_chosen} selected)'):
    sf_models = st.multiselect('StatsForecast (statistical)', list(sfm.SF_NAMES), key='sf_models', format_func=lambda m: sfm.SF_NAMES[m])
    ml_models = st.multiselect('MLForecast (machine learning)', ml_options, key='ml_models', format_func=lambda m: mlm.ML_NAMES[m])
    if NF_OK:
        nf_models = st.multiselect('NeuralForecast (deep learning)', list(nfm.NF_NAMES), key='nf_models', format_func=lambda m: nfm.NF_NAMES[m])
    else:
        nf_models = []
        st.warning(f'NeuralForecast is not available here ({NF_ERR[:80]}).')

with sb.expander('Advanced model options'):
    lags_txt = st.text_input('ML lags', key='lags', help='Which past values the ML models see. "1, 12" = last period and the same period last year.')
    try:
        lags = sorted({int(x) for x in lags_txt.replace(' ', '').split(',') if x})
        if not lags or min(lags) < 1:
            raise ValueError
    except ValueError:
        st.error('Lags must be positive whole numbers separated by commas, like 1, 2, 12. Using 1, 12.')
        lags = [1, 12]
    st.checkbox('ML: model the change, not the level (differencing)', key='difference',
                help='Trees cannot predict above the highest value they have seen. Modelling the change lets them follow a trend.')
    st.number_input('Neural: input size (look-back)', 2, 400, key='input_size')
    st.number_input('Neural: training steps', 20, 2000, step=20, key='max_steps')
    st.checkbox('80% and 95% prediction intervals (StatsForecast)', key='show_intervals')

with sb.expander('Save / load settings'):
    st.download_button('Save current settings', config.to_json(st.session_state), 'forecast_settings.json',
                       'application/json', width='stretch')
    cfg_file = st.file_uploader('Load a settings file (.json)', type=['json'], key='cfg_upload')
    if cfg_file is not None and st.session_state.get('_cfg_applied') != cfg_file.file_id:
        st.session_state._cfg_applied = cfg_file.file_id
        st.session_state._pending_cfg = cfg_file.getvalue()
        st.rerun()
    if st.session_state.get('_cfg_msg'):
        kind, msg = st.session_state._cfg_msg
        (st.success if kind == 'success' else st.error)(msg)

input_size, max_steps = int(st.session_state.input_size), int(st.session_state.max_steps)
levels = [80, 95] if st.session_state.show_intervals else None
n_models = len(sf_models) + len(ml_models) + len(nf_models)

# ---------------------------------------------------------------- main area
st.title('Forecast Arena')
st.caption('Statistical, machine-learning and deep-learning forecasts, back-tested side by side with Nixtla.')

tab_data, tab_run, tab_res, tab_future, tab_about = st.tabs(['Data & EDA', 'Run', 'Results', 'Future', 'About'])

# ---------------------------------------------------------------- tab: data & EDA
with tab_data:
    for n in notes:
        st.info(n)
    c = st.columns(4)
    c[0].metric('Rows', f'{len(data):,}')
    c[1].metric('From', str(data['ds'].min().date()))
    c[2].metric('To', str(data['ds'].max().date()))
    c[3].metric('Average', f"{data['y'].mean():,.2f}")

    fig = go.Figure(go.Scatter(x=data['ds'], y=data['y'], mode='lines', line=dict(color='#4C78A8')))
    fig.update_layout(height=350, template='plotly_white', margin=dict(t=20, b=20), yaxis_title='Value')
    st.plotly_chart(fig, width='stretch')

    with st.expander('Seasonal profile (every year on top of each other)', expanded=False):
        if season > 1 and len(data) >= 2 * season:
            st.plotly_chart(eda.seasonal_profile_plot(data, freq, int(season)), width='stretch')
            st.caption('Each thin line is one cycle (light = oldest, dark = newest); the red line is the average. '
                       'Lines with the same shape = a steady seasonal pattern. Lines that stack higher = growth.')
        else:
            st.info(f'The seasonal profile needs at least two full seasons ({2 * season} rows) and a season length above 1.')

    with st.expander('Trend and seasonality (decomposition)', expanded=False):
        if len(data) >= 2 * season and season > 1:
            st.plotly_chart(eda.decomposition_plot(data, int(season)), width='stretch')
            st.caption('Trend = the long-run direction. Seasonal = the repeating pattern. Residual = what is left over (noise).')
        else:
            st.info(f'Decomposition needs at least two full seasons ({2 * season} rows) and a season length above 1.')

    with st.expander('Is it stationary? (ADF and KPSS tests)', expanded=False):
        try:
            t = eda.stationarity_tests(data['y'])
            c1, c2 = st.columns(2)
            c1.metric('ADF p-value', f"{t['ADF p-value']:.3f}", help='Below 0.05 = stationary')
            c2.metric('KPSS p-value', f"{t['KPSS p-value']:.3f}", help='Above 0.05 = stationary')
            st.markdown(t['verdict'])
        except Exception as e:
            st.warning(f'Could not run the tests on this series: {e}')

    with st.expander('Autocorrelation (ACF and PACF)', expanded=False):
        d = st.radio('Show for', ['the series', 'the series differenced once'], horizontal=True)
        st.plotly_chart(eda.acf_pacf_plot(data['y'], max(2 * int(season), 24), diff=1 if 'differenced' in d else 0),
                        width='stretch')
        st.caption('Bars outside the red dashed lines are real patterns. A spike at the season length (e.g. 12) means a seasonal pattern.')

    with st.expander('Data table'):
        st.dataframe(data, width='stretch', hide_index=True)


# ---------------------------------------------------------------- tab: run
def run_backtest():
    """Back-test every chosen model, library by library, then build the leaderboard."""
    frames, timings = [], {}
    with st.status('Running back-tests…', expanded=True) as status:
        if sf_models:
            st.write(f'StatsForecast: {", ".join(sfm.SF_NAMES[m] for m in sf_models)}')
            t0 = time.time()
            frames.append(sfm.cross_validate_many(data, sf_models, h, n_windows, step, freq, int(season), level=levels))
            timings['StatsForecast'] = time.time() - t0
        if ml_models:
            st.write(f'MLForecast: {", ".join(mlm.ML_NAMES[m] for m in ml_models)}')
            t0 = time.time()
            frames.append(mlm.cross_validate_many(data, ml_models, h, n_windows, step, freq, lags, st.session_state.difference))
            timings['MLForecast'] = time.time() - t0
        if nf_models:
            st.write(f'NeuralForecast: {", ".join(nfm.NF_NAMES[m] for m in nf_models)} (training networks, the slow part)')
            t0 = time.time()
            frames.append(nfm.cross_validate_many(data, nf_models, h, n_windows, step, freq, input_size, max_steps=max_steps))
            timings['NeuralForecast'] = time.time() - t0
        status.update(label='Back-tests done', state='complete', expanded=False)
    cv = ev.merge_cv(frames)
    wm = ev.per_window_metrics(cv, data, int(season))
    return {'cv': cv, 'wm': wm, 'timings': timings, 'h': h, 'season': int(season),
            'library': {**{sfm.SF_NAMES[m]: ('StatsForecast', m) for m in sf_models},
                        **{mlm.ML_NAMES[m]: ('MLForecast', m) for m in ml_models},
                        **({nfm.NF_NAMES[m]: ('NeuralForecast', m) for m in nf_models} if NF_OK else {})}}


with tab_run:
    st.subheader('What will run')
    st.markdown(
        f'**{n_models} models** · horizon **{h}** · **{n_windows}** back-test windows, '
        f'moving **{step}** period(s) each time. Each window hides the next {h} periods, forecasts them, and scores the miss.')
    cols = st.columns(3)
    for col, lib, chosen, helpmap in [(cols[0], 'StatsForecast', sf_models, SF_HELP), (cols[1], 'MLForecast', ml_models, ML_HELP),
                                      (cols[2], 'NeuralForecast', nf_models, NF_HELP)]:
        col.markdown(f'**[{lib}]({DOCS[lib]})**')
        col.markdown('\n'.join(f'- {helpmap.get(m, m)}' for m in chosen) or '_none_')

    min_train = max(2 * int(season) if len(sf_models) else 0, max(lags) + 10 if ml_models else 0,
                    input_size + h if nf_models else 0, 10)
    problems = []
    try:
        check_enough_rows(len(data), h, n_windows, step, min_train)
    except DataError as e:
        problems.append(str(e))
    if n_models == 0:
        problems.append('Pick at least one model in the sidebar.')
    if 'seasonal_naive' not in sf_models:
        st.caption('Tip: keep SeasonalNaive in the run as the simple benchmark to beat.')
    if int(season) > 52 and set(sf_models) & {'auto_arima', 'auto_ets'}:
        st.warning(f'Season length {season} is long: AutoARIMA will be slow and AutoETS drops the seasonal part above 24.')
    req = len(sf_models) >= 2 and len(ml_models) >= 1 and len(nf_models) >= 1
    if not req and n_models:
        st.caption('For a full comparison, pick at least 2 StatsForecast, 1 MLForecast and 1 NeuralForecast model.')

    for p in problems:
        st.error(p)
    if st.button('Run back-test', type='primary', width='stretch', disabled=bool(problems)):
        try:
            st.session_state.results = run_backtest()
            st.session_state.pop('future', None)
            st.success('Done! Open the Results tab.')
        except Exception as e:
            st.error(f'The run failed: {e}')
            with st.expander('Technical details'):
                st.code(traceback.format_exc())

    with st.expander('Show me the code (for these settings)'):
        st.code(f'''import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import {", ".join(sfm.SF_NAMES[m] if m != 'rw_drift' else 'RandomWalkWithDrift' for m in sf_models) or "SeasonalNaive"}
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences
from neuralforecast import NeuralForecast
from neuralforecast.models import {", ".join(nfm.NF_NAMES[m] for m in nf_models) if NF_OK and nf_models else "MLP"}

df = ...  # columns: unique_id, ds, y

sf = StatsForecast(models=[...], freq="{freq}")          # season_length={season}
cv_sf = sf.cross_validation(df=df, h={h}, n_windows={n_windows}, step_size={step}, level={levels})

mlf = MLForecast(models={{...}}, freq="{freq}", lags={lags},
                 target_transforms={"[Differences([1])]" if st.session_state.difference else None})
cv_ml = mlf.cross_validation(df=df, h={h}, n_windows={n_windows}, step_size={step})

nf = NeuralForecast(models=[...], freq="{freq}")          # h={h}, input_size={input_size}, max_steps={max_steps}
cv_nf = nf.cross_validation(df=df, n_windows={n_windows}, step_size={step})
''', language='python')

# ---------------------------------------------------------------- tab: results
with tab_res:
    res = st.session_state.get('results')
    if not res:
        st.info('Run a back-test in the Run tab first.')
    else:
        cv, wm = res['cv'], res['wm']
        rank_by = st.columns([1, 3])[0].selectbox('Rank models by', ['RMSE', 'MAE', 'MAPE', 'sMAPE', 'MASE'], key='rank_by')
        lb = ev.leaderboard(wm, rank_by)
        lb.insert(1, 'Library', lb['Model'].map(lambda m: res['library'].get(m, ('?',))[0]))
        st.subheader('Leaderboard')
        st.caption(f'Average over {cv["cutoff"].nunique()} back-test windows, ranked by {rank_by} (lower is better).')
        fmt = {c: '{:,.3f}' for c in ['MAE', 'RMSE', 'MASE']} | {c: '{:.2f}%' for c in ['MAPE', 'sMAPE']}
        st.dataframe(lb.style.format(fmt, na_rep='–').highlight_min(subset=[rank_by], color='#c7e9c0'),
                     width='stretch', hide_index=True)
        with st.expander('What do these numbers mean?'):
            st.markdown('\n'.join(f'- **{k}**: {v}' for k, v in ev.METRIC_HELP.items()) +
                        '\n- **Windows won**: in how many back-test windows this model had the lowest error.')

        st.markdown('#### In plain English')
        st.markdown(ev.plain_summary(lb, rank_by))

        st.subheader('Top models vs actuals')
        top_n = st.slider('How many top models to show', 2, min(5, len(lb)), min(3, len(lb))) if len(lb) > 2 else len(lb)
        top = lb['Model'].head(top_n).tolist()
        cutoffs = sorted(cv['cutoff'].unique())
        hist = data[data['ds'] <= cv['ds'].max()]
        hist = hist[hist['ds'] >= pd.Timestamp(cutoffs[0]) - (pd.Timestamp(cutoffs[-1]) - pd.Timestamp(cutoffs[0])) - pd.Timedelta(days=1)]
        fig = go.Figure(go.Scatter(x=hist['ds'], y=hist['y'], name='Actual', line=dict(color='#8c8c8c', width=2)))
        for i, m in enumerate(top):
            for j, c0 in enumerate(cutoffs):
                w = cv[cv['cutoff'] == c0]
                fig.add_trace(go.Scatter(x=w['ds'], y=w[m], name=m, legendgroup=m, showlegend=j == 0,
                                         line=dict(color=PALETTE[i], dash='dash'), mode='lines+markers', marker=dict(size=4)))
                if i == 0 and f'{m}-lo-95' in w:
                    fig.add_trace(go.Scatter(x=list(w['ds']) + list(w['ds'])[::-1],
                                             y=list(w[f'{m}-hi-95']) + list(w[f'{m}-lo-95'])[::-1],
                                             fill='toself', fillcolor='rgba(228,87,86,0.12)', line=dict(width=0),
                                             name=f'{m} 95% band', legendgroup=f'{m}band', showlegend=j == 0, hoverinfo='skip'))
        for c0 in cutoffs:
            fig.add_vline(x=pd.Timestamp(c0), line_dash='dot', line_color='#bbb')
        fig.update_layout(height=450, template='plotly_white', margin=dict(t=20, b=20), hovermode='x unified',
                          legend=dict(orientation='h', y=-0.15))
        st.plotly_chart(fig, width='stretch')
        st.caption('Grey dotted lines = the "pretend today" of each back-test window. Dashed lines = what each model forecast from there.')

        st.subheader('Error in each window')
        pivot = wm.pivot(index='cutoff', columns='Model', values=rank_by)[lb['Model']]
        fig2 = go.Figure([go.Bar(x=[str(pd.Timestamp(c).date()) for c in pivot.index], y=pivot[m], name=m) for m in pivot.columns])
        fig2.update_layout(barmode='group', height=330, template='plotly_white', yaxis_title=rank_by, xaxis_title='Window start',
                           margin=dict(t=20, b=20), legend=dict(orientation='h', y=-0.25))
        st.plotly_chart(fig2, width='stretch')
        st.caption('A good model is low in every window, not just on average.')

        cov = ev.interval_coverage(cv, [80, 95])
        if len(cov):
            st.subheader('Do the prediction intervals hold up?')
            st.dataframe(cov.style.format({c: '{:.0f}%' for c in cov.columns if c != 'Model'}), width='stretch', hide_index=True)
            st.caption('A well-calibrated 95% band should contain the actual about 95% of the time. Much lower = the model is overconfident.')

        c1, c2 = st.columns(2)
        c1.download_button('Leaderboard (CSV)', lb.to_csv(index=False), 'leaderboard.csv', width='stretch')
        c2.download_button('All back-test forecasts (CSV)', cv.to_csv(index=False), 'backtest_forecasts.csv', width='stretch')
        st.caption('Run time: ' + ', '.join(f'{k} {v:.1f}s' for k, v in res['timings'].items()))

# ---------------------------------------------------------------- tab: future
with tab_future:
    res = st.session_state.get('results')
    if not res:
        st.info('Run a back-test first. The best models from it get refit on all your data here.')
    else:
        lb = ev.leaderboard(res['wm'], st.session_state.rank_by)
        top = lb['Model'].head(3).tolist()
        st.markdown(f'Refit the top 3 models (**{", ".join(top)}**) on **all** the data and forecast the next **{res["h"]}** periods.')
        if st.button('Forecast the future', type='primary'):
            try:
                with st.spinner('Refitting…'):
                    by_lib = {}
                    for m in top:
                        lib, key = res['library'][m]
                        by_lib.setdefault(lib, []).append(key)
                    parts = []
                    if 'StatsForecast' in by_lib:
                        parts.append(sfm.forecast_many(data, by_lib['StatsForecast'], res['h'], freq, res['season'], level=levels))
                    if 'MLForecast' in by_lib:
                        parts.append(mlm.forecast_many(data, by_lib['MLForecast'], res['h'], freq, lags, st.session_state.difference))
                    if 'NeuralForecast' in by_lib:
                        parts.append(nfm.forecast_many(data, by_lib['NeuralForecast'], res['h'], freq, input_size, max_steps=max_steps))
                    fut = parts[0]
                    for p in parts[1:]:
                        fut = fut.merge(p, on=['unique_id', 'ds'])
                    st.session_state.future = (fut, top)
            except Exception as e:
                st.error(f'Could not forecast: {e}')
        if st.session_state.get('future'):
            fut, top = st.session_state.future
            tail = data.tail(max(4 * res['h'], 3 * res['season']))
            fig = go.Figure(go.Scatter(x=tail['ds'], y=tail['y'], name='History', line=dict(color='#8c8c8c', width=2)))
            for i, m in enumerate(top):
                if f'{m}-lo-80' in fut:
                    for lv, a in [(95, 0.10), (80, 0.18)]:
                        fig.add_trace(go.Scatter(x=list(fut['ds']) + list(fut['ds'])[::-1], y=list(fut[f'{m}-hi-{lv}']) + list(fut[f'{m}-lo-{lv}'])[::-1],
                                                 fill='toself', fillcolor=f'rgba(76,120,168,{a})', line=dict(width=0),
                                                 name=f'{m} {lv}% band', hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=fut['ds'], y=fut[m], name=m, line=dict(color=PALETTE[i], dash='dash'), mode='lines+markers'))
            fig.update_layout(height=450, template='plotly_white', margin=dict(t=20, b=20), hovermode='x unified',
                              legend=dict(orientation='h', y=-0.15))
            st.plotly_chart(fig, width='stretch')
            with st.container(border=True):
                st.markdown('#### What to expect')
                mae = lb.set_index('Model').loc[top[0], 'MAE']
                st.markdown('\n'.join(f'- {b}' for b in ev.future_summary(fut, top, data, freq, res['season'], mae)))
                st.caption(f'Based on {top[0]}, the best model in the back-test. Forecasts assume the future behaves like the past; '
                           'a surprise (a strike, a rule change, a viral moment) would not be in the data.')
            show = fut[['ds'] + [c for c in fut.columns if c not in ('unique_id', 'ds')]]
            st.dataframe(show, width='stretch', hide_index=True)
            st.download_button('Future forecast (CSV)', show.to_csv(index=False), 'future_forecast.csv')

# ---------------------------------------------------------------- tab: about
with tab_about:
    st.markdown(Path(__file__).with_name('ABOUT.md').read_text())
