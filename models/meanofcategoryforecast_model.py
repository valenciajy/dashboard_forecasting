import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def run_mean(df, produk="SP"):
    """
    Evaluate Mean Forecast model using 80/20 split.
    Prediction for each period = mean of all historical actuals (training data only).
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

    # === 4️⃣ Mean forecast: predict all future values as mean of training data ===
    mean_value = train["Total Penjualan"].mean()
    predictions = np.full(len(test), mean_value)
    actual = test["Total Penjualan"].values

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


def forecast_next_months_mean(df, produk="SP", months_ahead=3):
    """
    Forecast next N months using Mean Forecast.
    All future values are assumed equal to the historical mean.
    """
    # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format tanggal dan urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === 3️⃣ Hitung rata-rata historis ===
    mean_value = df_prod["Total Penjualan"].mean()
    last_date = df_prod["Bulan"].max()

    # === 4️⃣ Buat tanggal masa depan ===
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=months_ahead, freq='MS')

    # === 5️⃣ Buat forecast dataframe ===
    forecast_df = pd.DataFrame({
        "Bulan": future_dates,
        "Predicted": [mean_value] * months_ahead
    })

    return forecast_df
