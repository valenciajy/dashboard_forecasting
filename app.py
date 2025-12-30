from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import check_password_hash
from tensorflow.keras.models import load_model
import os
import pandas as pd
from db import get_db_connection 
from upload_app import transform_sales, save_to_db
from preprocess import monthly_aggregate, prepare_sales_data_for_lstm
import joblib
import pandas as pd
from flask import Flask, request, jsonify
import numpy as np
import uuid
from werkzeug.utils import secure_filename
from models.arima_model import run_arima, forecast_next_months_arima
from models.arimax_model import run_arimax, forecast_next_months_arimax
from models.sarimax_model import run_sarimax, forecast_next_months_sarimax
from models.lstm_model import run_lstm, forecast_future_sales_lstm
from models.xgboost_model import run_xgboost, forecast_next_months_xgboost
from models.naiveforecast_model import run_naive, forecast_next_months_naive
from models.meanofcategoryforecast_model import run_mean, forecast_next_months_mean
from flask import Flask, render_template, request, redirect, url_for, flash
from datetime import date
import mysql.connector
import io
import base64
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = "rahasia_super"  # ganti dengan random key

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"  # kalau belum login, diarahkan ke /login

# model User untuk Flask-Login
class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password

@login_manager.user_loader
def load_user(user_id):
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM users WHERE id=%s", (user_id,))
    user = cursor.fetchone()
    conn.close()
    if user:
        return User(user['id'], user['username'], user['password'])
    return None

# ROUTES
@app.route('/')
def home():
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username=%s", (username,))
        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            user_obj = User(user['id'], user['username'], user['password'])
            login_user(user_obj)
            return redirect(url_for('dashboard'))
        else:
            error = "Username atau password salah!"
    return render_template('login.html', error=error)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template("index.html")

UPLOAD_FOLDER = "data"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({"message": "❌ No file part"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"message": "❌ No selected file"}), 400
        
        #amankan nama file
        filename = secure_filename(file.filename)
        #buat nama file unik
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        #tentukan path dan simpan file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        file.save(filepath)

        #panggil function di upload_app.py
        df = transform_sales(filepath)
        rows_saved = save_to_db(df)

        return jsonify({
            "message": f"✅ File uploaded ({rows_saved} rows saved, duplicates not inserted)",
            "rows_saved": rows_saved
        })

    except Exception as e:
        import traceback
        traceback.print_exc()   # print full error to terminal
        return jsonify({"message": f"❌ Upload error: {str(e)}"}), 500


@app.route("/forecast_future", methods=["GET"])
def forecast_future():
    conn = get_db_connection()
    df = monthly_aggregate(conn)
    print(df)

    #Ensure all columns have the correct names
    df = df.rename(columns={
        "Bulan": "Bulan",
        "nama_produk": "Produk",
        "Total Penjualan": "Total Penjualan"
    })

    #Ambil parameter produk dari query string
    produk = request.args.get("produk", "SP")
    model = request.args.get("model", "ARIMAX") 
    range = int(request.args.get("range", 3))

    #Convert and sort by date
    df["Bulan"] = pd.to_datetime(df["Bulan"])
    df = df.sort_values("Bulan")

    # Get last 12 months of actual data
    df["Bulan"] = pd.to_datetime(df["Bulan"])
    df = df.sort_values("Bulan")

    recent_actual = df[df["Produk"] == produk].iloc[-12:][["Bulan", "Total Penjualan"]].copy()

    recent_actual.rename(columns={"Total Penjualan": "Actual"}, inplace=True)

    # Forecast next 3 months
    if model == "ARIMAX":
        future_forecast = forecast_next_months_arimax(df, produk, range)
        future_forecast["Actual"] = None 

    elif model == "SARIMAX": 
        future_forecast = forecast_next_months_sarimax(df, produk, range)
        future_forecast["Actual"] = None 

    elif model == "ARIMA":
        future_forecast = forecast_next_months_arima(df, produk, range)
        future_forecast["Actual"] = None  

    elif model == "XGBoost":
        future_forecast = forecast_next_months_xgboost(df, produk, range)
        future_forecast["Actual"] = None

    elif model == "Naive":
        future_forecast = forecast_next_months_naive(df, produk, range)
        future_forecast["Actual"] = None

    elif model == "Mean":
        future_forecast = forecast_next_months_mean(df, produk, range)
        future_forecast["Actual"] = None

    elif model == "LSTM":
        df_daily = prepare_sales_data_for_lstm(conn, produk)
        for col in df_daily.columns:
            print(f"{col}: {df_daily[col].head().tolist()}")
        future_forecast = forecast_future_sales_lstm(df_daily, produk, range) 

    else:
        raise ValueError(f"❌ Unknown model name '{model}'. Use 'arimax', 'sarimax', or 'lstm'.")

    # Combine both
    combined = pd.concat([recent_actual, future_forecast], ignore_index=True)

    # Convert timestamps to strings for JSON serialization
    combined = combined.replace({np.nan: None})
    combined["Bulan"] = combined["Bulan"].astype(str)

    print("=== Combined Forecast Data ===")
    print(combined)

    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT jumlah_stok FROM data_stok WHERE produk = %s ORDER BY tanggal DESC LIMIT 1", (produk,))
    stock_row = cursor.fetchone()
    available_stock = stock_row["jumlah_stok"] if stock_row else 0

    # Get the first predicted value (next month)
    next_month_row = next((row for row in combined.to_dict(orient="records") 
                           if row["Actual"] is None and row["Predicted"] is not None), None)

    if next_month_row:
        next_pred = next_month_row["Predicted"]
    else:
        next_pred = None

    # Create notification message
    if next_pred is not None and next_pred > available_stock:
        notification = {
            "warning": True,
            "message": f"⚠️ Prediksi penjualan bulan depan ({round(next_pred)}) melebihi stok tersedia ({available_stock})."
        }
    else:
        notification = {
            "warning": False,
            "message": "Stok aman untuk bulan depan."
        }

    print("NOTIFICATION SENT:", notification)

    # Return data
    return jsonify({
        "forecast": combined.to_dict(orient="records"),
        "stock": available_stock,
        "notification": notification
    })
    

@app.route('/stock_data', methods=['GET', 'POST'])
def stock_data_page():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == 'POST':
        # The modal posts 'product' (e.g. 'SP') and 'new_stock'
        product_code = request.form.get('product')
        new_stock = request.form.get('new_stock')

        # Basic validation
        if not product_code or new_stock is None:
            flash("Missing product or stock value.", "error")
            cursor.close(); conn.close()
            return redirect(url_for('stock_data_page'))

        try:
            new_stock_int = int(new_stock)
            if new_stock_int < 0:
                raise ValueError("negative")
        except Exception:
            flash("Stock must be a non-negative integer.", "error")
            cursor.close(); conn.close()
            return redirect(url_for('stock_data_page'))

        today = date.today()

        update_sql = """
            UPDATE data_stok
               SET jumlah_stok = %s,
                   tanggal = %s
             WHERE produk = %s
            LIMIT 1
        """
        cursor.execute(update_sql, (new_stock_int, today, product_code))
        conn.commit()

        cursor.close(); conn.close()
        flash(f"Updated {product_code} to {new_stock_int}.", "success")
        return redirect(url_for('stock_data_page'))

    # GET: load current stock rows
    cursor.execute("SELECT * FROM data_stok ORDER BY id ASC")
    stocks = cursor.fetchall()

    cursor.close(); conn.close()
    return render_template("updatestock.html", stocks=stocks)


if __name__ == "__main__":
    print("✅ Available routes:")
    for rule in app.url_map.iter_rules():
        print(rule)
    app.run(debug=True)

# if __name__ == "__main__":
#     final_df = monthly_aggregate_from_db()

#     print("✅ Final preprocessed dataset:")
#     print(final_df.head(20).to_string())

#     forecast_df, metrics_df = walk_forward_arima(final_df)

#     print("\n=== Forecast Results ===")
#     print(forecast_df.head(20).to_string())

#     print("\n=== Metrics ===")
#     print(metrics_df)

