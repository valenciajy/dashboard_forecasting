import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

def run_lstm(df, lookback=7, test_size=0.2, epochs=50, batch_size=16):

    # === 1️⃣ Select features ===
    feature_cols = ['target_q', 'persentase_online', 'is_holiday', 'harga_rata2']
    data = df[feature_cols].values

    # === 2️⃣ Scaling ===
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    # === 3️⃣ Create sequences ===
    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i - lookback:i])  # previous 'lookback' days
            y.append(data[i, 0])            # target_q is the first column
        return np.array(X), np.array(y)

    X, y = create_sequences(scaled_data, lookback)

    # === 4️⃣ Split Train/Test ===
    split = int((1 - test_size) * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # === 5️⃣ Build Model ===
    model = Sequential([
        LSTM(64, activation='tanh', return_sequences=True, input_shape=(lookback, X.shape[2])),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')

    # === 6️⃣ Train Model ===
    early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1, callbacks=[early_stop])

    # === 7️⃣ Predict ===
    y_pred = model.predict(X_test)

    # === 8️⃣ Inverse scale only the target ===
    dummy_pred = np.zeros((len(y_pred), scaled_data.shape[1]))
    dummy_pred[:, 0] = y_pred[:, 0]
    inv_pred = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_test = np.zeros((len(y_test), scaled_data.shape[1]))
    dummy_test[:, 0] = y_test
    inv_test = scaler.inverse_transform(dummy_test)[:, 0]

    # === 9️⃣ Compute metrics ===
    mae = mean_absolute_error(inv_test, inv_pred)
    rmse = np.sqrt(mean_squared_error(inv_test, inv_pred))
    mape = np.mean(np.abs((inv_test - inv_pred) / (inv_test + 1e-8))) * 100  # avoid division by zero

    # === 🔟 Prepare results ===
    tanggal_test = df['tanggal'].iloc[-len(inv_test):].values  # match test dates
    forecast_df = pd.DataFrame({
        "Tanggal": tanggal_test,
        "Actual": inv_test,
        "Predicted": inv_pred
    })

    metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": f"{mape:.2f}%"
    }

    print("✅ LSTM model trained successfully")
    print(metrics)

    return forecast_df, metrics

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import datetime
import calendar

# import pandas as pd
import numpy as np
import datetime, calendar
from sklearn.preprocessing import MinMaxScaler

def forecast_future_sales_lstm(df, produk, months_ahead=3):
    # === 🗓️ 1️⃣ Find last month in data ===
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    last_month = df["tanggal"].max().to_period("M")
    formatted_month = last_month.strftime("%Y-%m")
    print(f"🗓️ Last month in data: {formatted_month}")

    # === 2️⃣ Convert months_ahead to total days ===
    start_date = pd.Period(last_month).to_timestamp()
    total_days = 0
    year, month = start_date.year, start_date.month

    for _ in range(months_ahead):
        month += 1
        if month > 12:
            month = 1
            year += 1
        total_days += calendar.monthrange(year, month)[1]

    print(f"📅 {months_ahead} months ahead = {total_days} days (from {formatted_month})")
    n_future = total_days

    # === 3️⃣ Hyperparameters by product ===
    if produk == "SP":
        lookback, train_frac, num_layers, dropout, batch, epoch = 30, 0.6, 3, 0.2, 128, 20
    elif produk == "RF":
        lookback, train_frac, num_layers, dropout, batch, epoch = 30, 0.6, 3, 0.2, 128, 30
    elif produk == "MO":
        lookback, train_frac, num_layers, dropout, batch, epoch = 30, 0.6, 3, 0.2, 64, 30
    else:
        lookback, train_frac, num_layers, dropout, batch, epoch = 30, 0.6, 3, 0.2, 128, 30

    # === 4️⃣ Sort and scale ===
    df = df.sort_values("tanggal").reset_index(drop=True)

    # === Remove outliers only for RF ===
    if produk == "RF":
        print("🔍 Removing outliers for product RF (IQR method)...")

        before_count = len(df)

        Q1 = df["target_q"].quantile(0.25)
        Q3 = df["target_q"].quantile(0.75)
        IQR = Q3 - Q1

        multiplier = 15.0 # adjust this to control strictness

        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR

        df = df[(df["target_q"] >= lower) & (df["target_q"] <= upper)]

        after_count = len(df)
        removed = before_count - after_count

        print(f"📌 Outliers removed: {removed} rows")
        print(f"📌 Rows before: {before_count}, after: {after_count}")

    elif produk == "SP":
        print("🔍 Removing outliers for product SP (IQR method)...")

        before_count = len(df)

        Q1 = df["target_q"].quantile(0.25)
        Q3 = df["target_q"].quantile(0.75)
        IQR = Q3 - Q1

        multiplier = 20.0 # adjust this to control strictness

        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR

        df = df[(df["target_q"] >= lower) & (df["target_q"] <= upper)]

        after_count = len(df)
        removed = before_count - after_count

        print(f"📌 Outliers removed: {removed} rows")
        print(f"📌 Rows before: {before_count}, after: {after_count}")
        
    features = ["target_q", "persentase_online", "is_holiday", "harga_rata2"]

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[features])

    # === 5️⃣ Create LSTM sequences ===
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    # === 6️⃣ Split train/test ===
    split = int(len(X) * train_frac)
    X_train, y_train = X[:split], y[:split]

    # === 7️⃣ Build model dynamically ===
    model = Sequential()
    model.add(LSTM(128, return_sequences=(num_layers > 1), input_shape=(lookback, scaled.shape[1])))
    model.add(Dropout(dropout))

    for i in range(1, num_layers):
        return_seq = i < (num_layers - 1)
        model.add(LSTM(64, return_sequences=return_seq))
        model.add(Dropout(dropout))

    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    # === 8️⃣ Train model ===
    model.fit(X_train, y_train, epochs=epoch, batch_size=batch, verbose=1)

    # === 9️⃣ Predict future days recursively ===
    last_seq = scaled[-lookback:].copy()
    future_preds = []

    for _ in range(n_future):
        pred_input = last_seq.reshape((1, lookback, scaled.shape[1]))
        pred_scaled = model.predict(pred_input, verbose=0)[0, 0]
        future_preds.append(pred_scaled)

        new_row = last_seq[-1].copy()
        new_row[0] = pred_scaled  # target_q
        # Add small realistic variations:
        new_row[1] = min(1, max(0, new_row[1] + np.random.normal(0, 0.01)))  # online %
        new_row[3] = new_row[3] * (1 + np.random.normal(0, 0.005))  # price variation

        last_seq = np.vstack([last_seq[1:], new_row])

    # === 🔁 10️⃣ Inverse transform predictions ===
    inv_scaled = np.zeros((len(future_preds), scaled.shape[1]))
    inv_scaled[:, 0] = future_preds
    future_sales = scaler.inverse_transform(inv_scaled)[:, 0]

    # === 📅 11️⃣ Build result DataFrame ===
    last_date = df["tanggal"].max()
    future_dates = [last_date + datetime.timedelta(days=i + 1) for i in range(n_future)]

    future_df = pd.DataFrame({
        "tanggal": future_dates,
        "predicted_sales": future_sales
    })
    future_df["bulan"] = future_df["tanggal"].dt.to_period("M").dt.to_timestamp()

    print(future_df.head(100))

    forecast_df = future_df.groupby("bulan", as_index=False)["predicted_sales"].sum()
    forecast_df.rename(columns={"bulan": "Bulan", "predicted_sales": "Predicted"}, inplace=True)

    print(f"✅ Forecast complete using {num_layers} LSTM layers, {epoch} epochs, dropout={dropout}, batch={batch}.")
    return forecast_df
