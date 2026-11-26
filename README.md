# TB Warna Prima

## Sistem Prediksi Pendapatan Bersih Bulanan

Prototype aplikasi berbasis web untuk mendukung perencanaan stok dan keuangan pada TB Warna Prima Sukoharjo.

## Tujuan Proyek

1. Memprediksi Pendapatan Bersih bulanan menggunakan metode Single Exponential Smoothing (SES).
2. Menganalisis data penjualan produk (POS) untuk mendukung perencanaan stok.
3. Menyajikan informasi keuangan dan produk melalui dashboard interaktif.

## Metode Penelitian

- Forecasting: Single Exponential Smoothing (SES).
- Parameter alpha: 0,1.
- Target awal: Prediksi September 2026 berdasarkan data Januari–Agustus 2026.
- Analisis POS: Frekuensi penjualan, Qty, tren produk, dan prioritas pemeriksaan stok.

## Teknologi

- Python 3.12.7
- Streamlit
- Pandas
- NumPy
- OpenPyXL
- Plotly
- SQLite

## Menjalankan Aplikasi

1. Aktifkan virtual environment.
2. Instal library:

   `pip install -r requirements.txt`

3. Jalankan aplikasi:

   `streamlit run app.py`

## Status Proyek

Dalam tahap pengembangan prototype untuk tugas akhir.

## Catatan Data

Dataset perusahaan tidak disertakan dalam repository publik karena merupakan data penelitian perusahaan.