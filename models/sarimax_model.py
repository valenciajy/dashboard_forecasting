import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

def run_sarimax(df, produk="SP"):
    """
    Train + evaluate SARIMAX (walk-forward) for a specific product.
    Returns: forecast DataFrame + metrics dict
    """
    # === 1️⃣ Filter & format ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === 2️⃣ Log-transform target ===
    df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])

    # === 3️⃣ Pilih kolom relevan ===
    df_prod = df_prod[
        ["Bulan", "Total Penjualan", "log_sales",
         "Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]
    ].reset_index(drop=True)

    # === 4️⃣ Split train/test (80/20) ===
    train_size = int(len(df_prod) * 0.8)
    train, test = df_prod.iloc[:train_size], df_prod.iloc[train_size:]

    endog_train = train["log_sales"]
    endog_test = test["log_sales"]
    exog_train = train[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]
    exog_test = test[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

    # === 5️⃣ Walk-forward SARIMAX ===
    history_y = list(endog_train)
    history_X = exog_train.copy()
    predictions_log = []

    order = (0, 1, 2)
    seasonal_order = (0, 1, 1, 12)

    for t in range(len(endog_test)):
        model = SARIMAX(
            history_y,
            exog=history_X,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        model_fit = model.fit(disp=False)

        yhat_log = model_fit.forecast(steps=1, exog=exog_test.iloc[t:t+1])
        predictions_log.append(yhat_log.values[0])

        # Update history
        history_y.append(endog_test.iloc[t])
        history_X = pd.concat([history_X, exog_test.iloc[t:t+1]])

    # === 6️⃣ Transform back to original scale ===
    predictions = np.expm1(predictions_log)
    actual = np.expm1(endog_test.values)

    # === 7️⃣ Evaluate ===
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

    metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": f"{mape:.2f}%"
    }

    forecast_df = pd.DataFrame({
        "Bulan": test["Bulan"].values,
        "Actual": actual,
        "Predicted": predictions
    })

    return forecast_df, metrics


# def forecast_next_months_sarimax(df, produk="SP",months_ahead=3):
#     """
#     Forecast 3 future months using SARIMAX fitted on full product data.
#     Returns: DataFrame of next 3 months' predictions
#     """
#     df_prod = df[df["Produk"] == produk].copy()
#     if df_prod.empty:
#         raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

#     df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
#     df_prod = df_prod.sort_values("Bulan")
#     df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])

#     endog = df_prod["log_sales"]
#     exog = df_prod[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

#     order = (0, 1, 2)
#     seasonal_order = (0, 1, 1, 12)
#     model = SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal_order,
#                     enforce_stationarity=False, enforce_invertibility=False)
#     model_fit = model.fit(disp=False)

#     # === Future dates (3 bulan) ===
#     last_date = df_prod["Bulan"].max()
#     future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=months_ahead, freq='MS')

#     # === Assume last exog values stay constant ===
#     last_exog = exog.iloc[-1]
#     future_exog = pd.DataFrame([last_exog.values] * months_ahead, columns=exog.columns)

#     # === Forecast ===
#     forecast_log = model_fit.forecast(steps=months_ahead, exog=future_exog)
#     forecast_values = np.expm1(forecast_log)

#     forecast_df = pd.DataFrame({
#         "Bulan": future_dates,
#         "Predicted": forecast_values
#     })

#     return forecast_df

#gkero opo bedoe
# def forecast_next_months_sarimax(df, produk="SP", months_ahead=12):
#     """
#     Forecast N future months using SARIMAX fitted on full product data.
#     Keeps seasonality and realistic fluctuations.
#     """
#     df_prod = df[df["Produk"] == produk].copy()
#     if df_prod.empty:
#         raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

#     # === Prepare data ===
#     df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
#     df_prod = df_prod.sort_values("Bulan")

#     use_log = produk in ["MO", "SP"]

#     if use_log:
#         df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])
#         endog = df_prod["log_sales"]
#     else:
#         endog = df_prod["Total Penjualan"]

#     # df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])

#     # endog = df_prod["log_sales"]
#     exog = df_prod[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

#     # order = (1, 1, 2)
#     if produk == "SP":
#         order = (0, 1, 2)
#     elif produk == "RF":
#         order = (1, 1, 2)
#     elif produk == "MO":
#         order = (0, 1, 1)
#     else:
#         # default jika produk tidak dikenali
#         order = (1, 1, 1)

#     # === Fit model ===
#     model = SARIMAX(
#         endog,
#         exog=exog,
#         order=order,              # small AR/MA for moderate smoothness
#         seasonal_order=(0, 1, 1, 12), # seasonality
#         enforce_stationarity=False,
#         enforce_invertibility=False
#     )
#     model_fit = model.fit(disp=False)

#     # === Create future dates ===
#     last_date = df_prod["Bulan"].max()
#     future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=months_ahead, freq='MS')

#     # === Extend exogenous variables slightly based on trend ===
#     last_exog = exog.iloc[-3:].mean()  # average last 3 months (smoother)
#     future_exog = pd.DataFrame([last_exog.values] * months_ahead, columns=exog.columns)

#     if use_log:
#         forecast = np.expm1(forecast)

#     # === Forecast ===
#     forecast_log = model_fit.forecast(steps=months_ahead, exog=future_exog)
#     forecast_values = np.expm1(forecast_log)

#     forecast_df = pd.DataFrame({
#         "Bulan": future_dates,
#         "Predicted": forecast_values
#     })

#     return forecast_df

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

def forecast_next_months_sarimax(df, produk="SP", months_ahead=12):
    """
    Forecast N future months using SARIMAX fitted on full product data.
    Applies log transform only for products: MO, SP.
    """

    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === Prepare data ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    if produk == "RF":
        before_count = len(df_prod)

        Q1 = df_prod["Total Penjualan"].quantile(0.25)
        Q3 = df_prod["Total Penjualan"].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df_prod = df_prod[(df_prod["Total Penjualan"] >= lower_bound) &
                        (df_prod["Total Penjualan"] <= upper_bound)]
        
        after_count = len(df_prod)
        removed_count = before_count - after_count

        print(f"📌 Outliers removed: {removed_count} rows")
        print(f"📌 Data count before: {before_count}, after: {after_count}")

        df_prod = df_prod.sort_values("Bulan")  # keep ordered

    use_log = produk in ["MO",  "SP"]

    if use_log:
        df_prod["log_sales"] = np.log1p(df_prod["Total Penjualan"])
        endog = df_prod["log_sales"]
    else:
        endog = df_prod["Total Penjualan"]

    exog = df_prod[["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)"]]

    # === Product-specific SARIMA order ===
    if produk == "SP":
        order = (0, 1, 2)
    elif produk == "RF":
        order = (1, 1, 2)
    elif produk == "MO":
        order = (0, 1, 1)
    else:
        order = (1, 1, 1)

    # === Fit model ===
    model = SARIMAX(
        endog,
        exog=exog,
        order=order,
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    model_fit = model.fit(disp=False)

    # === Create future dates ===
    last_date = df_prod["Bulan"].max()
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(),
                                 periods=months_ahead, freq='MS')

    # === Build future exogenous values ===
    last_exog = exog.iloc[-3:].mean()
    future_exog = pd.DataFrame([last_exog.values] * months_ahead, columns=exog.columns)

    # === Forecast ===
    forecast_log = model_fit.forecast(steps=months_ahead, exog=future_exog)

    # Inverse transform only if log used
    if use_log:
        forecast_values = np.expm1(forecast_log)
    else:
        forecast_values = forecast_log

    # Ensure no negative values
    forecast_values = np.maximum(forecast_values, 0)

    # === Result DF ===
    forecast_df = pd.DataFrame({
        "Bulan": future_dates,
        "Predicted": forecast_values
    })

    return forecast_df
