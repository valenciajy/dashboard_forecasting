import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# === 1️⃣ Walk-Forward XGBoost Evaluation ===
def run_xgboost(df, produk="SP"):
    """
    Train and evaluate XGBoost model for given produk using walk-forward validation.
    Returns forecast_df (actual vs predicted on test set) and metrics (MAE, RMSE, MAPE).
    """
    # === Filter produk ===
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    # === Format tanggal dan urutkan ===
    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan")

    # === Buat lag features ===
    df_prod["Lag1"] = df_prod["Total Penjualan"].shift(1)
    df_prod["Lag2"] = df_prod["Total Penjualan"].shift(2)
    df_prod = df_prod.dropna().reset_index(drop=True)

    # === Pilih fitur ===
    features = ["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)", "Lag1", "Lag2"]
    target = "Total Penjualan"

    # === Split train/test (80/20) ===
    train_size = int(len(df_prod) * 0.8)
    train, test = df_prod.iloc[:train_size], df_prod.iloc[train_size:]
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    # === Walk-forward loop ===
    history_X = X_train.copy()
    history_y = y_train.copy()
    predictions = []

    for t in range(len(X_test)):
        model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            colsample_bytree=0.9,
            gamma=0,
            random_state=42,
            objective="reg:squarederror"
        )
        model.fit(history_X, history_y)

        # Forecast 1 step ahead
        yhat = model.predict(X_test.iloc[t:t+1])[0]
        predictions.append(yhat)

        # Update history with actual data
        history_X = pd.concat([history_X, X_test.iloc[t:t+1]])
        history_y = pd.concat([history_y, y_test.iloc[t:t+1]])

    # === Evaluate ===
    actual = y_test.values
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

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


# === 2️⃣ Forecast Future Months Using Trained Model ===
# def forecast_next_months_xgboost(df, produk="SP", months_ahead=3):
#     """
#     Forecast next N months using XGBoost model trained on all available data.
#     """
#     df_prod = df[df["Produk"] == produk].copy()
#     if df_prod.empty:
#         raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

#     # Format and sort
#     df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
#     df_prod = df_prod.sort_values("Bulan")

#     # Create lags
#     df_prod["Lag1"] = df_prod["Total Penjualan"].shift(1)
#     df_prod["Lag2"] = df_prod["Total Penjualan"].shift(2)
#     df_prod = df_prod.dropna().reset_index(drop=True)

#     features = ["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)", "Lag1", "Lag2"]
#     X = df_prod[features]
#     y = df_prod["Total Penjualan"]

#     # Train model on full data
#     model = XGBRegressor(
#         n_estimators=200,
#         learning_rate=0.05,
#         max_depth=3,
#         subsample=0.9,
#         colsample_bytree=0.9,
#         gamma=0,
#         random_state=42,
#         objective="reg:squarederror"
#     )
#     model.fit(X, y)

#     # Start forecasting recursively
#     last_date = df_prod["Bulan"].max()
#     last_row = df_prod.iloc[-1].copy()
#     forecasts = []
#     future_dates = []

#     for i in range(months_ahead):
#         next_date = last_date + pd.offsets.MonthBegin(i + 1)
#         future_dates.append(next_date)

#         # Predict next month
#         X_next = np.array([[last_row["Harga Rata-Rata"],
#                             last_row["Persentase Online (%)"],
#                             last_row["Persentase Hari Libur (%)"],
#                             last_row["Lag1"],
#                             last_row["Lag2"]]])

#         yhat = model.predict(X_next)[0]
#         forecasts.append(yhat)

#         # Update lags recursively
#         last_row["Lag2"] = last_row["Lag1"]
#         last_row["Lag1"] = yhat

#     forecast_df = pd.DataFrame({
#         "Bulan": future_dates,
#         "Predicted": forecasts
#     })

#     return forecast_df


# def forecast_next_months_xgboost(df, produk="SP", months_ahead=3):
#     """
#     Forecast next N months using XGBoost model trained on all available data,
#     with lag features and product-specific best parameters.
#     Returns a DataFrame with columns ['Bulan', 'Predicted'].
#     """
#     import pandas as pd
#     import numpy as np
#     from xgboost import XGBRegressor

#     # ==== 1️⃣ Filter data per produk ====
#     df_prod = df[df["Produk"] == produk].copy()
#     if df_prod.empty:
#         raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

#     # ==== 2️⃣ Format & urutkan ====
#     df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
#     df_prod = df_prod.sort_values("Bulan").reset_index(drop=True)

#     # ==== 3️⃣ Buat lag features ====
#     df_prod["Lag1"] = df_prod["Total Penjualan"].shift(1)
#     df_prod["Lag2"] = df_prod["Total Penjualan"].shift(2)
#     df_prod = df_prod.dropna().reset_index(drop=True)

#     # ==== 4️⃣ Pilih fitur & target ====
#     features = ["Harga Rata-Rata", "Persentase Online (%)", "Persentase Hari Libur (%)", "Lag1", "Lag2"]
#     X = df_prod[features]
#     y = df_prod["Total Penjualan"]

#     # ==== 5️⃣ Parameter terbaik per produk ====
#     if produk == "SP":
#         best_params = {
#             'n_estimators': 200,
#             'learning_rate': 0.1,
#             'max_depth': 7,
#             'subsample': 1.0,
#             'colsample_bytree': 1.0,
#             'gamma': 0.2
#         }
#     elif produk == "RF":
#         best_params = {
#             'n_estimators': 200,
#             'learning_rate': 0.01,
#             'max_depth': 7,
#             'subsample': 1.0,
#             'colsample_bytree': 1.0,
#             'gamma': 0
#         }
#     elif produk == "MO":
#         best_params = {
#             'n_estimators': 200,
#             'learning_rate': 0.01,
#             'max_depth': 7,
#             'subsample': 1.0,
#             'colsample_bytree': 0.8,
#             'gamma': 0.1
#         }
#     else:
#         best_params = {
#             'n_estimators': 300,
#             'learning_rate': 0.05,
#             'max_depth': 3,
#             'subsample': 0.9,
#             'colsample_bytree': 0.9,
#             'gamma': 0
#         }

#     # ==== 6️⃣ Latih model ====
#     model = XGBRegressor(objective='reg:squarederror', random_state=42, **best_params)
#     model.fit(X, y)

#     # ==== 7️⃣ Forecast ke depan ====
#     last_date = df_prod["Bulan"].max()
#     last_row = df_prod.iloc[-1].copy()
#     forecasts, future_dates = [], []

#     for i in range(1, months_ahead + 1):
#         next_date = last_date + pd.offsets.MonthBegin(i)
#         future_dates.append(next_date)

#         X_next = np.array([[last_row["Harga Rata-Rata"],
#                             last_row["Persentase Online (%)"],
#                             last_row["Persentase Hari Libur (%)"],
#                             last_row["Lag1"],
#                             last_row["Lag2"]]])

#         # Prediksi bulan berikutnya
#         yhat = model.predict(X_next)[0]
#         forecasts.append(yhat)

#         # Update lags untuk prediksi selanjutnya
#         last_row["Lag2"] = last_row["Lag1"]
#         last_row["Lag1"] = yhat

#     # ==== 8️⃣ Kembalikan hasil ====
#     forecast_df = pd.DataFrame({
#         "Bulan": future_dates,
#         "Predicted": forecasts
#     })

#     return forecast_df
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def forecast_next_months_xgboost(df, produk="SP", months_ahead=12):
    """
    Forecast next N months using XGBoost model trained on all available data,
    with autoregressive updates and gradual drift of external features.
    Returns a forecast DataFrame and displays model evaluation + plot.
    """

    # ==== 1️⃣ Filter Data per Produk ====
    df_prod = df[df["Produk"] == produk].copy()
    if df_prod.empty:
        raise ValueError(f"Tidak ada data untuk produk '{produk}'.")

    df_prod["Bulan"] = pd.to_datetime(df_prod["Bulan"])
    df_prod = df_prod.sort_values("Bulan").reset_index(drop=True)

    # ==== 2️⃣ Feature & Target ====
    X = df_prod[['Harga Rata-Rata', 'Persentase Online (%)', 'Persentase Hari Libur (%)']]
    y = df_prod['Total Penjualan']
    y.index = df_prod['Bulan']

    # ==== 3️⃣ Train-Test Split ====
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # ==== 4️⃣ Best Parameters ====
    if produk == "SP":
        best_params = {
            'n_estimators': 200,
            'learning_rate': 0.1,
            'max_depth': 7,
            'subsample': 1.0,
            'colsample_bytree': 1.0,
            'gamma': 0.2
        }
    elif produk == "RF":
        best_params = {
            'n_estimators': 200,
            'learning_rate': 0.01,
            'max_depth': 7,
            'subsample': 1.0,
            'colsample_bytree': 1.0,
            'gamma': 0
        }
    elif produk == "MO":
        best_params = {
            'n_estimators': 200,
            'learning_rate': 0.01,
            'max_depth': 7,
            'subsample': 1.0,
            'colsample_bytree': 0.8,
            'gamma': 0.1
        }
    else:
        best_params = {
            'n_estimators': 300,
            'learning_rate': 0.05,
            'max_depth': 3,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'gamma': 0
        }

    # ==== 5️⃣ Train Model ====
    model = XGBRegressor(objective='reg:squarederror', random_state=42, **best_params)
    model.fit(X_train, y_train)

    # ==== 6️⃣ Evaluate ====
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    r2 = r2_score(y_test, y_pred)

    print(f"📊 Evaluation Metrics for {produk}:")
    print(f"✅ MAE  : {mae:.2f}")
    print(f"✅ RMSE : {rmse:.2f}")
    print(f"✅ MAPE : {mape:.2f}%")
    print(f"✅ R²    : {r2:.4f}")

    # ==== 7️⃣ Forecast Next N Months (Autoregressive Style) ====
    n_future = months_ahead
    future_months = pd.date_range(
        df_prod['Bulan'].max() + pd.offsets.MonthBegin(1),
        periods=n_future,
        freq='MS'
    )

    base_features = X.tail(1).copy().reset_index(drop=True)
    last_sales = y.iloc[-1]
    future_preds = []

    harga = base_features.loc[0, 'Harga Rata-Rata']
    online = base_features.loc[0, 'Persentase Online (%)']
    libur = base_features.loc[0, 'Persentase Hari Libur (%)']

    for i in range(n_future):
        # Gradual feature drift assumptions
        harga *= 1.01          # +1% monthly price growth
        online *= 1.005        # +0.5% more online sales
        libur *= 1.00          # assume holiday percentage stable

        # Construct features
        current_features = pd.DataFrame({
            'Harga Rata-Rata': [harga],
            'Persentase Online (%)': [online],
            'Persentase Hari Libur (%)': [libur],
        })

        # Predict next month
        next_pred = model.predict(current_features)[0]

        # Smooth transition (memory effect)
        next_pred = (next_pred + last_sales * 0.3) / 1.3
        # next_pred = 0.7 * next_pred + 0.3 * last_sales

        future_preds.append(next_pred)
        last_sales = next_pred

    forecast_df = pd.DataFrame({
        'Bulan': future_months,
        'Predicted': future_preds
    })

    # # ==== 8️⃣ Plot ====
    # plt.figure(figsize=(12, 6))
    # plt.plot(df_prod['Bulan'], y, color='black', label='Historical Sales')
    # plt.plot(y_test.index, y_pred, 'b--', label='Predicted (Test)')

    # extended_months = pd.concat([
    #     pd.Series(y_test.index[-1:]),
    #     pd.Series(future_months)
    # ])
    # extended_forecast = np.concatenate(([y_pred[-1]], future_preds))

    # plt.plot(extended_months, extended_forecast, 'r:', label=f'Forecast (Next {months_ahead} Months)')

    # plt.title(f"Total Penjualan Forecast - {produk}")
    # plt.xlabel('Bulan')
    # plt.ylabel('Total Penjualan')
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    # ==== 9️⃣ Display Forecast Table ====
    print(f"\n📅 Forecast {months_ahead} Bulan ke Depan:")
    print(forecast_df)

    return forecast_df
