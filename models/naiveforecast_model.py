import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def run_naive(df, produk="SP"):
    """
    Evaluate Naive Forecast model using 80/20 split.
    The prediction for each period = previous period's actual value.
    """
    # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format tanggal dan urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan").reset_index(drop=True)

    # === 3️⃣ Split train/test (80/20) ===
    train_size = int(len(df_prod) * 0.8)
    train, test = df_prod.iloc[:train_size], df_prod.iloc[train_size:]

    # === 4️⃣ Naive forecast: predict next value = last observed value ===
    predictions = test["Total Penjualan"].shift(1)
    predictions.iloc[0] = train["Total Penjualan"].iloc[-1]  # first test prediction = last train actual

    actual = test["Total Penjualan"].values
    predictions = predictions.values

    # === 5️⃣ Evaluate ===
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

    # === 6️⃣ Prepare results ===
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


def forecast_next_months_naive(df, produk="SP", months_ahead=3):
    """
    Forecast next N months using Naive Forecast.
    Future values are assumed to be equal to the last observed value.
    """
    # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format tanggal dan urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === 3️⃣ Ambil nilai terakhir ===
    last_value = df_prod["Total Penjualan"].iloc[-1]
    last_date = df_prod["Bulan"].max()

    # === 4️⃣ Buat tanggal masa depan ===
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=months_ahead, freq='MS')

    # === 5️⃣ Buat forecast dataframe ===
    forecast_df = pd.DataFrame({
        "Bulan": future_dates,
        "Predicted": [last_value] * months_ahead
    })

    return forecast_df
