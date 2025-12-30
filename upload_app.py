import os
import pandas as pd
import mysql.connector
from flask import Flask, request, jsonify
from pandas.errors import EmptyDataError, ParserError
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def read_uploaded_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()

    try:
        if ext == ".csv":
            return pd.read_csv(filepath)
        elif ext in [".xls", ".xlsx"]:
            return pd.read_excel(filepath)
        else:
            raise ValueError("Format file tidak didukung. Gunakan CSV atau Excel.")
    except (EmptyDataError, ParserError) as e:
        raise ValueError(f"File CSV/Excel tidak valid: {str(e)}")
    except Exception:
        raise ValueError("File rusak atau bukan file CSV / Excel yang valid.")


def transform_sales(filepath):
    raw_df = read_uploaded_file(filepath)

    # 🔒 VALIDASI STRUKTUR FILE
    MIN_COLS = 12
    if raw_df.shape[1] < MIN_COLS:
        raise ValueError(
            f"Format file salah: jumlah kolom {raw_df.shape[1]} "
            f"(minimal {MIN_COLS} kolom sesuai template)"
        )

    # Rename columns to col0, col1, ...
    raw_df = raw_df.dropna(axis=1, how='all')
    raw_df.columns = [f"col{i}" for i in range(len(raw_df.columns))]

    # Helper to extract product rows
    def extract_product_rows(df, product_code, attr_name, qty_col, price_col, total_col):
        return pd.DataFrame({
            "NO. NOTA": df["col0"],
            "NAMA PELANGGAN": df["col1"],
            "TANGGAL": df["col2"],
            "NAMA PRODUK": product_code,
            "ATTRIBUTE": attr_name,
            "JUMLAH": pd.to_numeric(df[qty_col], errors='coerce').fillna(0).astype(int),
            "HARGA": pd.to_numeric(df[price_col], errors='coerce').fillna(0).astype(int),
            "TOTAL": pd.to_numeric(df[total_col], errors='coerce').fillna(0).astype(int)
        })

    # Extract for each type
    spray_df = extract_product_rows(raw_df, "SP", "SPRAY", "col3", "col4", "col5")
    refil_df = extract_product_rows(raw_df, "RF", "REFIL", "col6", "col7", "col8")
    mo_df    = extract_product_rows(raw_df, "MO", "MO", "col9", "col10", "col11")

    # Combine
    df = pd.concat([spray_df, refil_df, mo_df], ignore_index=True)

    # Clean data
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"], errors='coerce')

    # Filter hanya baris dengan tanggal valid & no_nota valid
    df = df[
        (df["JUMLAH"] > 0) &
        (df["TOTAL"] > 0) &
        (~df["NO. NOTA"].astype(str).str.contains("PENJUALAN", case=False, na=False)) &
        (~df["NO. NOTA"].astype(str).str.startswith("TOTAL", na=False)) &
        (df["TANGGAL"].notna())
    ]

    # Add sales channel (online/offline flag)
    df["SALURAN PENJUALAN"] = df["NAMA PELANGGAN"].str.contains(
        "TOPED|SHOPEE|TIKTOK|TIK TOK|SP -|TP -|TT -",
        case=False, na=False
    ).astype(int)

    return df


def save_to_db(df):
    # koneksi ke database
    conn = mysql.connector.connect(
        host="localhost",
        user="root",          
        password="", 
        database="forecasting_db"   
    )
    cursor = conn.cursor()

    # query insert
    insert_query = """
        INSERT INTO penjualan 
        (no_nota, nama_pelanggan, tanggal, nama_produk, attribute, jumlah, harga, total, saluran_penjualan)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """

    check_query = """
        SELECT COUNT(*) FROM penjualan
        WHERE no_nota = %s AND nama_produk = %s AND attribute = %s
    """

    inserted_count = 0  # ✅ counter

    for _, row in df.iterrows():
        #mengecek apa ada no nota, produk yang sama di db
        no_nota = None if pd.isna(row["NO. NOTA"]) else str(row["NO. NOTA"])
        nama_produk = None if pd.isna(row["NAMA PRODUK"]) else str(row["NAMA PRODUK"])
        attribute = None if pd.isna(row["ATTRIBUTE"]) else str(row["ATTRIBUTE"])

        # Check duplicate
        cursor.execute(check_query, (no_nota, nama_produk, attribute))
        exists = cursor.fetchone()[0]

        if exists == 0:
            cursor.execute(insert_query, (
                no_nota,
                None if pd.isna(row["NAMA PELANGGAN"]) else str(row["NAMA PELANGGAN"]),
                row["TANGGAL"].strftime("%Y-%m-%d") if not pd.isna(row["TANGGAL"]) else None,
                nama_produk,
                attribute,
                int(row["JUMLAH"]) if not pd.isna(row["JUMLAH"]) else 0,
                int(row["HARGA"]) if not pd.isna(row["HARGA"]) else 0,
                int(row["TOTAL"]) if not pd.isna(row["TOTAL"]) else 0,
                int(row["SALURAN PENJUALAN"]) if not pd.isna(row["SALURAN PENJUALAN"]) else 0
            ))
            inserted_count += 1  

    conn.commit()
    cursor.close()
    conn.close()

    return inserted_count


