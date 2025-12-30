import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

def run_arima(df, produk="SP"):
    """
    Train and evaluate ARIMA model using walk-forward validation (no exogenous variables).
    Returns forecast_df (Actual vs Predicted) and metrics (MAE, RMSE, MAPE).
    """

    # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format tanggal & urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === 3️⃣ Log-transform target ===
    df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])

    # === 4️⃣ Split train/test (80/20) ===
    train_size = int(len(df_prod) * 0.8)
    train, test = df_prod.iloc[:train_size], df_prod.iloc[train_size:]

    endog_train = train["log_sales"]
    endog_test = test["log_sales"]

    # === 5️⃣ Walk-forward validation ===
    history = list(endog_train)
    predictions_log = []

    order = (1, 1, 2)  # You can tune this

    for t in range(len(endog_test)):
        model = ARIMA(history, order=order)
        model_fit = model.fit()

        # Forecast 1 step ahead
        yhat_log = model_fit.forecast(steps=1)[0]
        predictions_log.append(yhat_log)

        # Update history
        history.append(endog_test.iloc[t])

    # === 6️⃣ Transform back to original scale ===
    predictions = np.expm1(predictions_log)
    actual = np.expm1(endog_test.values)

    # === 7️⃣ Evaluate ===
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

    # === 8️⃣ Prepare results ===
    forecast_df = pd.DataFrame({
        "Bulan": test["Bulan"].values,
        "Actual": actual,
        "Predicted": predictions
    })

    metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": f"{mape:.2f}%"
    }

    return forecast_df, metrics

def forecast_next_months_arima(df, produk="SP", months_ahead=3):
    """
    Forecast next N months using ARIMA model (no exogenous variables).
    """
    # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format & urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    use_log = produk in ["MO", "SP", "RF"]

    if use_log:
        df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])
        endog = df_prod["log_sales"]
    else:
        endog = df_prod["Total Penjualan"]

    # order = (1, 1, 2)
    if produk == "SP":
        order = (0, 2, 3)
    elif produk == "RF":
        order = (0, 2, 2)
    elif produk == "MO":
        order = (0, 1, 3)
    else:
        # default jika produk tidak dikenali
        order = (1, 1, 1)

    model = ARIMA(endog, order=order)
    model_fit = model.fit()

    # === 5️⃣ Forecast future ===
    forecast = model_fit.forecast(steps=months_ahead)

    if use_log:
        forecast = np.expm1(forecast)

    # === 6️⃣ Create future date range ===
    last_date = df_prod["Bulan"].max()
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=months_ahead, freq="MS")

    # === 7️⃣ Return forecast ===
    forecast_df = pd.DataFrame({
        "Bulan": future_dates,
        "Predicted": forecast
    })

    return forecast_df

