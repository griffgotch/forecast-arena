# Forecast Arena

A Streamlit app that back-tests statistical, machine-learning and deep-learning forecasting models side by side
with Nixtla's three libraries (StatsForecast, MLForecast, NeuralForecast) and ranks them on a leaderboard.

**Live app:** https://forecast-arena.streamlit.app/

## Features

- Upload any CSV (or use a sample dataset), pick the date column and the target
- Run **several models from all three libraries in one run**
- **Rolling back-tests** with Nixtla's `cross_validation` over several windows
- **Leaderboard**: MAE, RMSE, MAPE, sMAPE and MASE averaged over the windows, plus how many windows each model won
- **Combined plot** of the top models against the actuals, and an error-per-window chart
- **Save and load settings** as a JSON file
- **Graceful handling of bad input**: broken or empty CSV, no date column, non-numeric target, repeated or missing dates, too few rows for the horizon
- Extras: EDA tab (decomposition, ACF/PACF, ADF + KPSS with a plain-language verdict), 80% / 95% prediction intervals with
  coverage check, a plain-English summary of the results, a "show me the code" panel, docs links, and a future forecast from the top 3 models

## Architecture

```
streamlit_app.py          the user interface only (sidebar, tabs, plots)
data_loading.py           read the CSV, detect columns and frequency, clean into Nixtla format (unique_id, ds, y)
evaluation.py             metrics per back-test window, leaderboard, interval coverage, plain-English summary
eda.py                    decomposition, ACF/PACF, ADF/KPSS tests
config.py                 save / load the sidebar settings as JSON
sample_data.py            sample datasets (from the course template)
full_pipeline/
  df_statsforecast.py     course template + build_models / cross_validate_many / forecast_many
  df_mlforecast.py        course template + the same three functions for MLForecast
  df_neuralforecast.py    course template + the same three functions for NeuralForecast
```

### How the three Nixtla packages fit together

All three take the same long data format (`unique_id`, `ds`, `y`) and return `cross_validation` output in the same
shape (`unique_id`, `ds`, `cutoff`, `y`, one column per model). So each module runs its own models, and
`evaluation.merge_cv` joins the three results on `unique_id`, `ds`, `cutoff`. From there every model is scored the
same way, whatever library it came from.

| | StatsForecast | MLForecast | NeuralForecast |
|---|---|---|---|
| Models | AutoARIMA, AutoETS, SeasonalNaive, ... | LightGBM, XGBoost, RandomForest, ... | MLP, NHITS, LSTM, ... |
| Horizon strategy | recursive | recursive (with differencing) | multi-output (direct) |
| Back-test | refit every window | refit every window | trained once, then forecasts each window |

## Run it locally

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On a Mac, XGBoost and LightGBM need OpenMP: `conda install -c conda-forge llvm-openmp` (or `brew install libomp`).
Without it those two models just drop out of the list.

## Deploy on Streamlit Cloud

1. Push this folder to a public GitHub repo.
2. At [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repo, branch `main`, file `streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**, then **Deploy**.

`requirements.txt` installs the CPU-only build of PyTorch on Linux, which keeps the install small enough for Streamlit Cloud.

## Built with

Starts from the Nixtla + Streamlit template from Prof. Jahangiry's Deep Forecasting course (USU). The template's three
modules are kept and extended; everything else is new.
