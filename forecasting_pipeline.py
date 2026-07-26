# =====================================================================
# PGCB Hourly Generation (Bangladesh) — Forecasting Pipeline
# RA Recruitment Task — Part A (ML/DL) + data exports for Part B (Streamlit)
#
# CHANGES IN THIS VERSION vs. your original:
#   1. Full history is preserved end-to-end. Nothing is truncated to a
#      recent window at any step — whatever date range your raw file
#      actually contains (2015-2025, 2024-2025, whatever) is what ends
#      up in the exported CSVs.
#   2. Auto-detects and prints the true min/max date range instead of
#      assuming one — check this output, since your screenshot suggests
#      the raw file may only cover ~2024-2025, not all the way to 2015.
#   3. Adds a SECOND, daily-aggregated export (pgcb_dashboard_data_daily.csv).
#      Plotting 10 years of HOURLY data (~87,600 points) in a browser
#      chart is slow and laggy. The Streamlit app will use the daily
#      file for the "full history" overview chart, and the hourly file
#      for whatever specific date range the user searches/zooms into.
#   4. Saves a tiny pgcb_meta.json with the true start/end dates so the
#      Streamlit date-picker can set its min/max bounds automatically
#      instead of a hardcoded range.
#
# HOW TO USE IN GOOGLE COLAB:
#   1. Open a new Colab notebook (colab.research.google.com)
#   2. Paste this ENTIRE file into one cell, or split at the "# %%"
#      markers into separate cells (Colab does this automatically if
#      you paste the whole thing and use Runtime > Run all).
#   3. Run top to bottom. Takes ~5-10 minutes total (LSTM training is
#      the slow part).
#   4. At the end, FOUR files are saved and auto-downloaded:
#        - pgcb_dashboard_data.csv        (full cleaned hourly history)
#        - pgcb_dashboard_data_daily.csv  (daily-aggregated, for fast
#                                           full-range overview charts)
#        - pgcb_forecast_results.csv      (test-period actual/forecast/
#                                           CI/anomaly)
#        - pgcb_model_metrics.csv         (MAE/RMSE/MAPE per model)
#        - pgcb_meta.json                 (true date range + row counts)
#      Keep all five together in the same folder as streamlit_app.py.
# =====================================================================

# %% 0. Install/import
!pip install -q xgboost kaleido --quiet

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")
np.random.seed(42)
tf.random.set_seed(42)

# %% 1. Download + load dataset
!wget -q "https://archive.ics.uci.edu/static/public/1175/pgcb+hourly+generation+dataset+(bangladesh).zip" -O pgcb_data.zip
!unzip -o -q pgcb_data.zip -d pgcb_data
!ls pgcb_data

df = pd.read_excel("pgcb_data/PGCB_date_power_demand.xlsx")
print("Raw shape:", df.shape)
df.head()

# %% 2. Column mapping
COL_DATETIME = "datetime"
COL_DEMAND = "demand_mw"        # forecast target -> horizon = next 1 hour
COL_LOADSHED = "load_shedding"
SOURCE_COLS = ["gas", "liquid_fuel", "coal", "hydro", "solar", "wind",
               "india_bheramara_hvdc", "india_tripura", "india_adani", "nepal"]

# %% 3. Build clean hourly index — FULL RANGE, no truncation
df_raw = df.copy()
df_raw["timestamp"] = pd.to_datetime(df_raw[COL_DATETIME])
df_raw = df_raw.sort_values("timestamp").set_index("timestamp").drop(columns=[COL_DATETIME])
df_raw[SOURCE_COLS] = df_raw[SOURCE_COLS].fillna(0)

# --- EDA: missing values BEFORE cleaning (screenshot this for the report) ---
missing_pct = df_raw.isna().mean().sort_values(ascending=False) * 100
missing_pct = missing_pct[missing_pct > 0]
if len(missing_pct):
    fig_missing = px.bar(missing_pct, title="Missing Values by Column (% of rows)",
                          labels={"value": "% missing", "index": "column"})
    fig_missing.update_layout(showlegend=False)
    fig_missing.show()
else:
    print("No missing values in raw numeric columns before resampling.")

numeric_cols = df_raw.select_dtypes(include="number").columns
# reindex to a COMPLETE hourly grid spanning the true min->max of the raw
# file, so gaps show up as NaN (and get interpolated below) instead of
# silently vanishing.
full_hourly_index = pd.date_range(df_raw.index.min(), df_raw.index.max(), freq="h")
df_raw = df_raw[numeric_cols].resample("h").mean().reindex(full_hourly_index)

TRUE_START = df_raw.index.min()
TRUE_END = df_raw.index.max()
print(f"TRUE data range in raw file: {TRUE_START}  ->  {TRUE_END}")
print(f"Total span: {(TRUE_END - TRUE_START).days} days "
      f"(~{(TRUE_END - TRUE_START).days / 365.25:.1f} years)")
print("Rows after hourly resample:", len(df_raw))

# %% 4. Fix known data issues in demand column
# 4a. Decimal-shift errors: demand ~10x generation on some rows -> divide by 10
ratio = df_raw[COL_DEMAND] / df_raw["generation_mw"].replace(0, np.nan)
decimal_error_mask = ratio.between(9, 11, inclusive="both")
print(f"Correcting {decimal_error_mask.sum()} likely decimal-shift errors")
df_raw.loc[decimal_error_mask, COL_DEMAND] = df_raw.loc[decimal_error_mask, COL_DEMAND] / 10

# 4b. Remaining unrealistic spikes -> null out and time-interpolate
UPPER_BOUND = 20000
remaining_bad = df_raw[COL_DEMAND] > UPPER_BOUND
print(f"Interpolating {remaining_bad.sum()} remaining unrealistic values")
df_raw.loc[remaining_bad, COL_DEMAND] = np.nan
# no `limit` cap here — with a multi-year span, long real gaps shouldn't
# be silently left as NaN and dropped; interpolate the full gap, then
# only drop rows that are still NaN at the very edges of the series.
df_raw[COL_DEMAND] = df_raw[COL_DEMAND].interpolate(method="time", limit_direction="both")
df_raw = df_raw.dropna(subset=[COL_DEMAND])
print("Max demand after cleaning:", df_raw[COL_DEMAND].max())
print("Rows remaining after cleaning:", len(df_raw))

# 4c. Fill remaining small gaps in supporting columns
df_raw["generation_mw"] = df_raw["generation_mw"].interpolate(method="time", limit_direction="both")
df_raw[COL_LOADSHED] = df_raw[COL_LOADSHED].fillna(0)
df_raw[SOURCE_COLS] = df_raw[SOURCE_COLS].ffill().bfill().fillna(0)

# 4d. Clean the per-source generation columns the same way (corrupted spikes)
for col in SOURCE_COLS:
    col_cap = 20000
    bad = df_raw[col] > col_cap
    if bad.sum() > 0:
        df_raw.loc[bad, col] = np.nan
    df_raw.loc[df_raw[col] < 0, col] = np.nan
    df_raw[col] = df_raw[col].interpolate(method="time", limit_direction="both").fillna(0)

print("\nFinal cleaned shape:", df_raw.shape)
print(f"Final date range: {df_raw.index.min()}  ->  {df_raw.index.max()}")

# --- EDA: demand distribution + hourly/weekly pattern (screenshot these) ---
fig_dist = px.histogram(df_raw, x=COL_DEMAND, nbins=60, title="Distribution of Hourly Demand (MW)")
fig_dist.show()

hourly_pattern = df_raw.groupby(df_raw.index.hour)[COL_DEMAND].mean()
fig_hourly = px.line(hourly_pattern, title="Average Demand by Hour of Day",
                      labels={"index": "Hour", "value": "Avg Demand (MW)"})
fig_hourly.show()

# full-history overview so you can visually confirm all years are present
fig_full = px.line(df_raw, y=COL_DEMAND, title="Full History — Hourly Demand (MW)")
fig_full.show()

corr = df_raw[[COL_DEMAND, COL_LOADSHED] + SOURCE_COLS].corr()
fig_corr, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation Matrix — Demand, Loadshedding, Generation Sources")
plt.tight_layout()
plt.show()

# %% 5. Feature engineering
df_feat = df_raw.copy()
df_feat["hour"] = df_feat.index.hour
df_feat["dayofweek"] = df_feat.index.dayofweek
df_feat["month"] = df_feat.index.month
df_feat["is_weekend"] = df_feat["dayofweek"].isin([4, 5]).astype(int)  # Fri/Sat weekend in BD
df_feat["hour_sin"] = np.sin(2 * np.pi * df_feat["hour"] / 24)
df_feat["hour_cos"] = np.cos(2 * np.pi * df_feat["hour"] / 24)
df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat["dayofweek"] / 7)
df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat["dayofweek"] / 7)
df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12)
df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12)

for lag in [1, 24, 168]:  # 1h, 1 day, 1 week
    df_feat[f"lag_{lag}"] = df_feat[COL_DEMAND].shift(lag)

df_feat["roll_mean_24"] = df_feat[COL_DEMAND].shift(1).rolling(24).mean()
df_feat["roll_std_24"] = df_feat[COL_DEMAND].shift(1).rolling(24).std()

df_feat_model = df_feat.dropna(subset=[f"lag_{l}" for l in [1, 24, 168]] + ["roll_mean_24", "roll_std_24"])
print("Shape after feature engineering (for modeling):", df_feat_model.shape)

FEATURE_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                 "is_weekend", "lag_1", "lag_24", "lag_168", "roll_mean_24", "roll_std_24"]

# %% 6. Time-based train/val/test split — FORECAST HORIZON: 1 hour ahead
TEST_DAYS = 14
VAL_DAYS = 14
test_start = df_feat_model.index.max() - pd.Timedelta(days=TEST_DAYS)
val_start = test_start - pd.Timedelta(days=VAL_DAYS)

train_df = df_feat_model[df_feat_model.index < val_start]
val_df = df_feat_model[(df_feat_model.index >= val_start) & (df_feat_model.index < test_start)]
test_df = df_feat_model[df_feat_model.index >= test_start]
print("Train:", train_df.shape, "Val:", val_df.shape, "Test:", test_df.shape)

# %% 7. Metrics helper
def metrics(y_true, y_pred, label=""):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"{label:15s} MAE={mae:8.2f}  RMSE={rmse:8.2f}  MAPE={mape:6.2f}%")
    return {"model": label, "MAE": mae, "RMSE": rmse, "MAPE": mape}

results = []

# %% 8. Naive baseline (t-24h) — sanity-check floor for the real models
results.append(metrics(test_df[COL_DEMAND], test_df["lag_24"], "Naive (t-24h)"))

# %% 9. Random Forest (classical model #1)
rf_model = RandomForestRegressor(
    n_estimators=300, max_depth=12, min_samples_leaf=3,
    n_jobs=-1, random_state=42
)
rf_model.fit(train_df[FEATURE_COLS], train_df[COL_DEMAND])
rf_pred = rf_model.predict(test_df[FEATURE_COLS])
results.append(metrics(test_df[COL_DEMAND], rf_pred, "Random Forest"))

# %% 10. XGBoost (classical model #2)
xgb_model = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_model.fit(
    train_df[FEATURE_COLS], train_df[COL_DEMAND],
    eval_set=[(val_df[FEATURE_COLS], val_df[COL_DEMAND])],
    verbose=False
)
xgb_pred = xgb_model.predict(test_df[FEATURE_COLS])
results.append(metrics(test_df[COL_DEMAND], xgb_pred, "XGBoost"))

# %% 11. LSTM (deep learning model)
LOOKBACK = 48  # past 48 hours -> predict next hour

scaler = MinMaxScaler()
scaled_target = scaler.fit_transform(df_feat_model[[COL_DEMAND]])
scaled_series = pd.Series(scaled_target.flatten(), index=df_feat_model.index)

def make_windows(series, lookback):
    values = series.values
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i])
        y.append(values[i])
    return np.array(X), np.array(y)

X_all, y_all = make_windows(scaled_series, LOOKBACK)
idx_all = scaled_series.index[LOOKBACK:]

train_mask = idx_all < val_start
val_mask = (idx_all >= val_start) & (idx_all < test_start)
test_mask = idx_all >= test_start

X_train, y_train = X_all[train_mask].reshape(-1, LOOKBACK, 1), y_all[train_mask]
X_val, y_val = X_all[val_mask].reshape(-1, LOOKBACK, 1), y_all[val_mask]
X_test, y_test = X_all[test_mask].reshape(-1, LOOKBACK, 1), y_all[test_mask]

lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(LOOKBACK, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])
lstm_model.compile(optimizer="adam", loss="mse")
early_stop = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)

history = lstm_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50, batch_size=64,
    callbacks=[early_stop], verbose=1
)

# training curve (nice screenshot for the report)
fig_loss = px.line(pd.DataFrame({"train_loss": history.history["loss"],
                                  "val_loss": history.history["val_loss"]}),
                    title="LSTM Training vs Validation Loss")
fig_loss.show()

lstm_pred_scaled = lstm_model.predict(X_test).flatten()
lstm_pred = scaler.inverse_transform(lstm_pred_scaled.reshape(-1, 1)).flatten()
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
results.append(metrics(y_test_actual, lstm_pred, "LSTM"))

# %% 12. Results table + comparison chart
results_df = pd.DataFrame(results)
print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))

best_model = results_df.loc[results_df["MAE"].idxmin(), "model"]
print(f"\nBest model by MAE: {best_model}")

fig_compare = go.Figure()
for m in ["MAE", "RMSE"]:
    fig_compare.add_trace(go.Bar(x=results_df["model"], y=results_df[m], name=m))
fig_compare.update_layout(title="Model Comparison — Error Metrics (lower is better)", barmode="group")
fig_compare.show()

fig_mape = px.bar(results_df, x="model", y="MAPE", title="Model Comparison — MAPE (%)",
                   text_auto=".2f")
fig_mape.show()

# %% 13. Actual vs Predicted plot (required by Part A.5) — best model
best_pred_map = {"Random Forest": rf_pred, "XGBoost": xgb_pred, "LSTM": lstm_pred,
                  "Naive (t-24h)": test_df["lag_24"].values}
best_pred = best_pred_map[best_model]
fig_best = go.Figure()
fig_best.add_trace(go.Scatter(x=test_df.index, y=test_df[COL_DEMAND],
                               name="Actual", line=dict(color="#1f77b4")))
fig_best.add_trace(go.Scatter(x=test_df.index, y=best_pred,
                               name=f"{best_model} Forecast", line=dict(color="#2ca02c", dash="dash")))
fig_best.update_layout(title=f"Actual vs Predicted — {best_model} (Test Period)",
                        yaxis_title="Demand (MW)", height=500)
fig_best.show()

# %% 14. Confidence band (90%) + anomaly flags, built on the BEST model's residuals
residuals = test_df[COL_DEMAND].values - best_pred
resid_std = residuals.std()
ci_z = 1.645  # ~90% interval

forecast_df = pd.DataFrame({
    "timestamp": test_df.index,
    "actual": test_df[COL_DEMAND].values,
    "rf_pred": rf_pred,
    "xgb_pred": xgb_pred,
    "lstm_pred": lstm_pred,
    "best_model_pred": best_pred,
}).set_index("timestamp")

forecast_df["lower_90"] = forecast_df["best_model_pred"] - ci_z * resid_std
forecast_df["upper_90"] = forecast_df["best_model_pred"] + ci_z * resid_std

anomaly_threshold = 3 * resid_std
forecast_df["residual"] = forecast_df["actual"] - forecast_df["best_model_pred"]
forecast_df["is_anomaly"] = forecast_df["residual"].abs() > anomaly_threshold
print(f"Flagged {forecast_df['is_anomaly'].sum()} anomalous hours (|residual| > 3*std of {best_model})")

# preview with confidence band
fig_ci = go.Figure()
fig_ci.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["upper_90"],
                             line=dict(width=0), showlegend=False))
fig_ci.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["lower_90"],
                             fill="tonexty", fillcolor="rgba(44,160,44,0.15)",
                             line=dict(width=0), name="90% Confidence Band"))
fig_ci.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["actual"],
                             name="Actual", line=dict(color="#1f77b4")))
fig_ci.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["best_model_pred"],
                             name=f"{best_model} Forecast", line=dict(color="#2ca02c", dash="dash")))
anom_points = forecast_df[forecast_df["is_anomaly"]]
fig_ci.add_trace(go.Scatter(x=anom_points.index, y=anom_points["actual"], mode="markers",
                             marker=dict(color="red", size=9, symbol="x"),
                             name=f"Anomaly ({len(anom_points)})"))
fig_ci.update_layout(title=f"Forecast with 90% Confidence Band — {best_model}",
                      yaxis_title="Demand (MW)", height=550, legend=dict(orientation="h", y=1.1))
fig_ci.show()

# %% 15. Export files the Streamlit app reads — FULL RANGE, hourly + daily
# 15a. Full hourly history (this is what "search any period" will filter)
df_hourly_export = df_raw.reset_index().rename(columns={"index": "timestamp"})
if "timestamp" not in df_hourly_export.columns:
    df_hourly_export = df_hourly_export.rename(columns={df_hourly_export.columns[0]: "timestamp"})
df_hourly_export.to_csv("pgcb_dashboard_data.csv", index=False)

# 15b. Daily aggregation — mean for levels, sum for load-shedding — for a
# fast full-history overview chart (10 years hourly = ~87.6k points, which
# is heavy to render; 10 years daily = ~3.6k points, which is instant)
agg_map = {c: "mean" for c in [COL_DEMAND, "generation_mw"] + SOURCE_COLS if c in df_raw.columns}
if COL_LOADSHED in df_raw.columns:
    agg_map[COL_LOADSHED] = "sum"
df_daily = df_raw.resample("D").agg(agg_map)
df_daily_export = df_daily.reset_index().rename(columns={"index": "timestamp"})
if "timestamp" not in df_daily_export.columns:
    df_daily_export = df_daily_export.rename(columns={df_daily_export.columns[0]: "timestamp"})
df_daily_export.to_csv("pgcb_dashboard_data_daily.csv", index=False)

# 15c. Forecast + metrics (unchanged)
forecast_export = forecast_df.reset_index()
forecast_export.to_csv("pgcb_forecast_results.csv", index=False)

results_df["best_model"] = results_df["model"] == best_model
results_df.to_csv("pgcb_model_metrics.csv", index=False)

# 15d. Metadata — true date bounds for the Streamlit date picker
meta = {
    "data_start": str(df_raw.index.min()),
    "data_end": str(df_raw.index.max()),
    "n_hourly_rows": int(len(df_raw)),
    "n_daily_rows": int(len(df_daily)),
    "best_model": best_model,
}
with open("pgcb_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nSaved: pgcb_dashboard_data.csv, pgcb_dashboard_data_daily.csv, "
      "pgcb_forecast_results.csv, pgcb_model_metrics.csv, pgcb_meta.json")
print(f"Confirmed export date range: {meta['data_start']} -> {meta['data_end']}")

# auto-download in Colab (comment out if running locally/Jupyter)
try:
    from google.colab import files
    files.download("pgcb_dashboard_data.csv")
    files.download("pgcb_dashboard_data_daily.csv")
    files.download("pgcb_forecast_results.csv")
    files.download("pgcb_model_metrics.csv")
    files.download("pgcb_meta.json")
except ImportError:
    print("Not running in Colab — files are saved in the working directory, download manually.")

# %% 16. (OPTIONAL) Launch the Streamlit app directly inside this Colab
# session for a quick live preview before you deploy it properly. Upload
# streamlit_app.py to the Colab file browser first (left sidebar > Files),
# or !wget it from your own GitHub repo, then run this cell.
#
# !pip install -q streamlit --quiet
# !wget -q -O - https://loca.lt/mytunnelpassword   # shows the tunnel password you may be asked for
# !streamlit run streamlit_app.py &>/content/logs.txt &
# import time; time.sleep(5)
# !npx --yes localtunnel --port 8501
#
# Click the printed URL, paste the password from the first command if asked,
# and the dashboard opens in a new tab. For the actual demo video, deploy
# to share.streamlit.io (free) instead — it gives you a stable public link.

print("\nDone. Next step: upload pgcb_dashboard_data.csv, pgcb_dashboard_data_daily.csv, "
      "pgcb_forecast_results.csv, pgcb_model_metrics.csv, pgcb_meta.json, and streamlit_app.py "
      "to a GitHub repo and deploy on https://share.streamlit.io for the live dashboard + demo video.")

