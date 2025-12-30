import statsmodels.api as sm
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

def run_arimax(df, produk="SP"):
     # === 1️⃣ Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()

    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === 2️⃣ Format tanggal dan urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === 3️⃣ Log-transform target ===
    df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])

    # === 4️⃣ Pilih kolom relevan ===
    df_prod = df_prod[
        ["Bulan", "Total Penjualan", "log_sales",
         "Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]
    ].reset_index(drop=True)

    # === 5️⃣ Split train/test (80/20) ===
    train_size = int(len(df_prod) * 0.8)
    train, test = df_prod.iloc[:train_size], df_prod.iloc[train_size:]

    # === 6️⃣ Endogen & eksogen ===
    endog_train = train["log_sales"]
    endog_test = test["log_sales"]
    exog_train = train[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]
    exog_test = test[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

    # === 7️⃣ Walk-forward ARIMAX ===
    history_y = list(endog_train)
    history_X = exog_train.copy()
    predictions_log = []

    # order = (1, 1, 2)
    if produk == "SP":
        order = (1, 1, 2)
    elif produk == "RF":
        order = (0, 1, 2)
    elif produk == "MO":
        order = (0, 1, 2)
    else:
        # default jika produk tidak dikenali
        order = (1, 1, 1)

    for t in range(len(endog_test)):
        model = SARIMAX(history_y, exog=history_X, order=order,
                        enforce_stationarity=False, enforce_invertibility=False)
        model_fit = model.fit(disp=False)

        # Forecast one step ahead
        yhat_log = model_fit.forecast(steps=1, exog=exog_test.iloc[t:t+1])
        predictions_log.append(yhat_log.values[0])

        # Update history
        history_y.append(endog_test.iloc[t])
        history_X = pd.concat([history_X, exog_test.iloc[t:t+1]])

    # === 8️⃣ Transform back to original scale ===
    predictions = np.expm1(predictions_log)
    actual = np.expm1(endog_test.values)

    # === 9️⃣ Evaluate ===
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

    # === 🔟 Prepare results ===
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


def forecast_next_months_arimax(df, produk="SP", months_ahead=12):
    """
    Forecast next N months using ARIMAX model (trend-based, reproducible).
    """
    import pandas as pd
    import numpy as np
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    # Fix random seed for reproducibility
    np.random.seed(42)

    # === Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === Format tanggal ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    use_log = produk in ["MO", "SP"]

    if use_log:
        df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])
        endog_full = df_prod["log_sales"]
    else:
        endog_full = df_prod["Total Penjualan"]

    # === Variabel endogen & eksogen ===
    # endog_full = df_prod["Total Penjualan"]
    exog_full = df_prod[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

    # === Parameter ARIMAX per produk ===
    if produk == "SP":
        order = (1, 1, 2)
    elif produk == "RF":
        order = (0, 1, 2)
    elif produk == "MO":
        order = (0, 1, 2)
    else:
        order = (1, 1, 1)

    # === Train model ===
    model_final = SARIMAX(endog_full, exog=exog_full, order=order,
                          enforce_stationarity=False, enforce_invertibility=False)
    model_final_fit = model_final.fit(disp=False)

    # === Future months ===
    last_date = df_prod["Bulan"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1),
                                 periods=months_ahead, freq='MS')

    # === Future exogenous variables (trend-based, reproducible) ===
    future_exog = pd.DataFrame({
        'Harga Rata-Rata': np.linspace(df_prod['Harga Rata-Rata'].iloc[-1],
                                       df_prod['Harga Rata-Rata'].iloc[-1] * 1.05, months_ahead),
        'Persentase Online (%)': np.linspace(df_prod['Persentase Online (%)'].iloc[-1],
                                             df_prod['Persentase Online (%)'].iloc[-1] * 1.03, months_ahead),
        'Persentase Hari Libur (%)': np.random.uniform(
            df_prod['Persentase Hari Libur (%)'].min(),
            df_prod['Persentase Hari Libur (%)'].max(),
            months_ahead)
    }, index=future_dates)

    forecast_future = model_final_fit.forecast(steps=months_ahead, exog=future_exog)

    if use_log:
        forecast_values = np.expm1(forecast_future)
    else:
        forecast_values = forecast_future

    forecast_df = pd.DataFrame({
        'Bulan': future_dates,
        'Predicted': forecast_values
    })

    return forecast_df
