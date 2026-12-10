### What this app does

Forecast Arena puts three kinds of forecasting models in the same ring and scores them fairly:

| Library | Kind of model | Examples here |
|---|---|---|
| **StatsForecast** | Classic statistics | AutoARIMA, AutoETS, SeasonalNaive (the benchmark) |
| **MLForecast** | Machine learning on lag features | LightGBM, XGBoost, Random forest |
| **NeuralForecast** | Deep learning | MLP, NHITS, LSTM |

### How the models are tested (rolling back-test)

Instead of one train/test split, the app pretends it is in the past several times:

1. Pick a "pretend today" (a **cutoff**), hide everything after it.
2. Train on the data up to the cutoff and forecast the next *h* periods.
3. Compare to what really happened, then move the cutoff forward and repeat.

The metrics are averaged over all these **windows**, so one lucky or unlucky stretch can't decide the winner.
This uses Nixtla's `cross_validation` in all three libraries.

**How each library forecasts the horizon:**
- StatsForecast models forecast the whole horizon from one fitted model (recursive by nature).
- MLForecast is **recursive**: it predicts one step, feeds that prediction back in as a lag, and repeats.
  With differencing on, it models the *change* from one period to the next so trees can follow a trend.
- NeuralForecast is **multi-output (direct)**: the network outputs all *h* steps at once. Each network is
  trained once on the data before the first window, then forecasts each window from the real data before it.

### Reading the results

- **MAE**: average miss in your data's units.
- **RMSE**: like MAE but punishes big misses more.
- **MAPE / sMAPE**: the miss as a percentage.
- **MASE**: below 1 means the model beats "same as last season".
- **Windows won**: how often a model was the best in a single window. Consistency matters.
- **Interval coverage**: a 95% band should contain the actual about 95% of the time.

### Data handling

Dates are parsed and sorted, repeated dates are averaged, missing dates are added back to make a regular
series, and missing values are filled the way you choose in the sidebar (interpolate by default).
Bad files get a plain-English message instead of a crash.
