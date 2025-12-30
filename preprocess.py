import pandas as pd
import holidays
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

def monthly_aggregate(connection):
    # 1. Ambil data penjualan dari database
    df = pd.read_sql("SELECT * FROM penjualan", connection)

    # 2. Pastikan kolom tanggal datetime
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")

    # 3. Buat kolom Bulan (YYYY-MM)
    unique_dates = df["tanggal"].sort_values().unique()[:50]
    print(unique_dates)

    df["Bulan"] = df["tanggal"].dt.to_period("M").astype(str)

    # ===== Total Penjualan per Bulan & Produk =====
    total_sales = (
        df.groupby(["Bulan", "nama_produk"], as_index=False)
          .agg({"jumlah": "sum"})
          .rename(columns={"jumlah": "Total Penjualan"})
    )

    # ===== Harga Rata-Rata per Bulan & Produk =====
    avg_price = (
        df.groupby(["Bulan", "nama_produk"], as_index=False)
          .agg({"harga": "mean"})
          .rename(columns={"harga": "Harga Rata-Rata"})
    )
    avg_price["Harga Rata-Rata"] = avg_price["Harga Rata-Rata"].round(0).astype(int)

    # ===== Persentase Online per Bulan & Produk =====
    online_percentage = (
        df.groupby(["Bulan", "nama_produk"], as_index=False)
          .agg(
              total_orders=("jumlah", "sum"),
              online_orders=("saluran_penjualan", 
                             lambda x: (x * df.loc[x.index, "jumlah"]).sum())
          )
    )
    online_percentage["Persentase Online (%)"] = (
        online_percentage["online_orders"] / online_percentage["total_orders"] * 100
    ).round(2)
    online_percentage = online_percentage[["Bulan", "nama_produk", "Persentase Online (%)"]]

    # ===== Persentase Hari Libur (pake pandas holidays) =====
    years_in_data = df["tanggal"].dt.year.unique()
    indo_holidays = holidays.country_holidays("ID", years=years_in_data)

    full_dates = pd.DataFrame({
        "tanggal": pd.date_range(start=df["tanggal"].min(), end=df["tanggal"].max(), freq="D")
    })
    full_dates["HARI LIBUR"] = full_dates["tanggal"].apply(
        lambda x: 1 if (x in indo_holidays or x.weekday() == 6) else 0
    )

    holiday_percentage = (
        full_dates
        .groupby(full_dates["tanggal"].dt.to_period("M"))
        .agg(
            total_days=("tanggal", "count"),
            holiday_days=("HARI LIBUR", "sum")
        )
        .reset_index()
    )
    holiday_percentage["Persentase Hari Libur (%)"] = (
        holiday_percentage["holiday_days"] / holiday_percentage["total_days"] * 100
    ).round(2)
    holiday_percentage.rename(columns={"tanggal": "Bulan"}, inplace=True)
    holiday_percentage["Bulan"] = holiday_percentage["Bulan"].astype(str)
    holiday_percentage = holiday_percentage[["Bulan", "Persentase Hari Libur (%)"]]

    # ===== Gabungkan Semua =====
    final_df = (
        total_sales
        .merge(avg_price, on=["Bulan", "nama_produk"], how="left")
        .merge(online_percentage, on=["Bulan", "nama_produk"], how="left")
        .merge(holiday_percentage, on="Bulan", how="left")
    )

    # Urutkan hasil
    final_df.sort_values(by=["Bulan", "nama_produk"], inplace=True)

    return final_df

def prepare_sales_data_for_lstm(connection, product_name):

    # === Load Data ===
    df_all = pd.read_sql("SELECT * FROM penjualan", connection)

    df = df_all[df_all["nama_produk"] == product_name].copy()
    print(f"🔎 Filtered product '{product_name}' → {len(df)} rows")

    required_cols = [
        'id', 'no_nota', 'nama_pelanggan', 'tanggal',
        'nama_produk', 'attribute', 'jumlah', 'harga',
        'total', 'saluran_penjualan'
    ]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # === Ensure date type ===
    df['tanggal'] = pd.to_datetime(df['tanggal'], errors='coerce')
    # print(f"❗ Null tanggal count after conversion: {df['tanggal'].isna().sum()}")
    
    df = df.dropna(subset=['tanggal'])

    # === Aggregate & Pivot ===
    grouped = (
        df.groupby(['tanggal', 'nama_produk', 'saluran_penjualan'])
        .agg({'jumlah': 'sum', 'total': 'sum'})
        .reset_index()
    )
    # print(grouped.head(10))

    # print(f"✅ Grouped: {len(grouped)} rows")

    pivot = grouped.pivot_table(
        index=['tanggal', 'nama_produk'],
        columns='saluran_penjualan',
        values=['jumlah', 'total'],
        aggfunc='sum',
        fill_value=0
    ).reset_index()

    # Flatten columns safely
    pivot.columns = [
        'tanggal', 'nama_produk',
        'jumlah_offline', 'jumlah_online',
        'total_offline', 'total_online'
    ]

    df_pivot = pivot.copy()
    # print(df_pivot.head(10))

    # === Additional Features ===
    df_pivot['harga_rata2'] = (
        (df_pivot['total_offline'] + df_pivot['total_online']) /
        (df_pivot['jumlah_offline'] + df_pivot['jumlah_online'])
    ).replace([np.inf, -np.inf, np.nan], 0)

    df_pivot['persentase_online'] = np.where(
        (df_pivot['total_offline'] + df_pivot['total_online']) > 0,
        (df_pivot['total_online'] /
         (df_pivot['total_offline'] + df_pivot['total_online'])) * 100,
        0
    ).round(2)

    indo = holidays.Indonesia(
        years=range(df_pivot['tanggal'].dt.year.min(),
                    df_pivot['tanggal'].dt.year.max() + 1)
    )
    df_pivot['is_holiday'] = df_pivot['tanggal'].apply(
        lambda x: 1 if (x in indo or x.weekday() == 6) else 0
    )

    # print(df_pivot.head(10))

    # === Filter Product ===
    df = df_pivot[df_pivot['nama_produk'] == product_name].sort_values('tanggal').reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows found for product '{product_name}'.")

    # === Add Target & Select Columns ===
    df['target_q'] = df['jumlah_offline'] + df['jumlah_online']
    df = df[['tanggal', 'nama_produk', 'target_q', 'persentase_online', 'is_holiday', 'harga_rata2']]

    # Drop rows without date and sort
    df = df.dropna(subset=['tanggal']).sort_values(['nama_produk', 'tanggal'])
    df['tanggal'] = pd.to_datetime(df['tanggal'])

    filled_dfs = []

    # Loop through each product
    for produk, df_prod in df.groupby('nama_produk'):
        start_date = df_prod['tanggal'].min()
        end_date = df_prod['tanggal'].max()

        # 🗓️ Extend to the *last day of that month*
        end_of_month = end_date + pd.offsets.MonthEnd(0)

        # Create full date range up to the last day of the month
        full_dates = pd.date_range(start=start_date, end=end_of_month, freq='D')

        # Reindex to include all dates
        df_prod = df_prod.set_index('tanggal').reindex(full_dates).reset_index()

        # Rename index column to 'tanggal'
        df_prod.rename(columns={'index': 'tanggal'}, inplace=True)

        # Add back the product name
        df_prod['nama_produk'] = produk

        # Fill numeric columns with 0
        for col in ['jumlah', 'total', 'target_q', 'persentase_online', 'is_holiday', 'harga_rata2']:
            if col in df_prod.columns:
                df_prod[col] = df_prod[col].fillna(0)

        filled_dfs.append(df_prod)

    # Combine all products
    df = pd.concat(filled_dfs, ignore_index=True)

    print("✅ Missing dates filled (ending with last day of month)")
    print(df.tail(10))


    print(f"✅ Data preparation complete for product '{product_name}' — rows: {len(df)}")

    return df
