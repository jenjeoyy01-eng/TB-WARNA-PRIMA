"""
Analisis POS TB Warna Prima.

Implementasi ringkas dari STEP 4F, 4G, 4H, dan 17C-17F
pada NOTEBOOK_TOKO_BANGUNAN (2).ipynb.

Batasan:
- Analisis bersifat deskriptif, bukan forecasting Qty per SKU.
- Qty negatif dipertahankan untuk audit dan tidak masuk Qty positif.
- SKU tanpa Kode Stock tidak dimasukkan ke agregasi per SKU.
- Qty antar-SKU tidak dibandingkan langsung karena satuan tidak tersedia.
- Hasil prioritas berarti prioritas pemeriksaan persediaan, bukan jumlah restock.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


STATUS_MASTER_KONSISTEN = "Master konsisten pada data yang terbaca"
STATUS_MASTER_PERLU_VERIFIKASI = "Perlu verifikasi master produk"


def _modus(series: pd.Series):
    mode = series.dropna().mode()
    return mode.iloc[0] if len(mode) else np.nan


def analyze_pos(
    pos: pd.DataFrame,
    financial_all: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | dict]:
    """
    Membentuk ringkasan dan prioritas POS sesuai notebook eksperimen.

    Parameter
    ---------
    pos:
        DataFrame hasil load_dataset()["pos"].
    financial_all:
        DataFrame hasil load_dataset()["financial_all"] untuk audit
        kecocokan tanggal POS dengan worksheet operasional.

    Return
    ------
    Dictionary berisi audit, master SKU, panel Qty harian/bulanan,
    ringkasan SKU, tren, top produk, rekomendasi prioritas, dan ranking.
    """
    required = {
        "tanggal", "sheet", "baris_excel", "golongan", "nama_barang",
        "kode_stock", "qty_raw", "nilai_pos", "laba_pos",
    }
    missing = required.difference(pos.columns)
    if missing:
        raise ValueError(
            "Kolom POS tidak lengkap. Kolom yang belum tersedia: "
            + ", ".join(sorted(missing))
        )

    df_pos = pos.copy()
    if df_pos.empty:
        empty = pd.DataFrame()
        return {
            "pos": df_pos,
            "audit": empty,
            "sku_master": empty,
            "sku_daily": empty,
            "sku_monthly_qty": empty,
            "ringkasan_sku": empty,
            "tren_qty_produk": empty,
            "produk_frekuensi_tertinggi": empty,
            "produk_nilai_tertinggi": empty,
            "produk_laba_tertinggi": empty,
            "prioritas_produk": empty,
            "ranking_prioritas": empty,
            "top_10_prioritas": empty,
            "periode": {},
            "summary": {"baris_pos": 0, "kode_stock_valid": 0},
        }

    # STEP 4G: normalisasi dan audit tanpa menghapus baris sumber.
    df_pos["tanggal"] = pd.to_datetime(df_pos["tanggal"]).dt.normalize()
    df_pos["nama_barang"] = df_pos["nama_barang"].astype(str).str.strip()
    df_pos["kode_stock"] = df_pos["kode_stock"].replace(
        r"^\s*$", np.nan, regex=True
    )
    df_pos["qty_raw"] = pd.to_numeric(df_pos["qty_raw"], errors="coerce")
    df_pos["nilai_pos"] = pd.to_numeric(df_pos["nilai_pos"], errors="coerce")
    df_pos["laba_pos"] = pd.to_numeric(df_pos["laba_pos"], errors="coerce")
    df_pos["qty_positif"] = df_pos["qty_raw"].clip(lower=0)
    df_pos["qty_negatif"] = df_pos["qty_raw"].clip(upper=0)

    df_valid = df_pos.loc[df_pos["kode_stock"].notna()].copy()
    df_tanpa_kode = df_pos.loc[df_pos["kode_stock"].isna()].copy()
    df_qty_negatif = df_pos.loc[df_pos["qty_raw"] < 0].copy()
    df_nilai_kosong_qty_aktif = df_pos.loc[
        df_pos["nilai_pos"].isna() & (df_pos["qty_raw"] != 0)
    ].copy()

    jumlah_nama_per_kode = df_valid.groupby("kode_stock")["nama_barang"].nunique()
    kode_banyak_nama = jumlah_nama_per_kode[jumlah_nama_per_kode > 1]
    jumlah_kode_per_nama = df_valid.groupby("nama_barang")["kode_stock"].nunique()
    nama_banyak_kode = jumlah_kode_per_nama[jumlah_kode_per_nama > 1]

    tanggal_pos_lengkap = pd.DatetimeIndex(
        sorted(df_pos["tanggal"].dropna().unique())
    )
    tanggal_operasional = set()
    if financial_all is not None and not financial_all.empty:
        tanggal_operasional = set(
            pd.to_datetime(
                financial_all.loc[
                    financial_all["net"].notna(), "date"
                ]
            ).dt.normalize()
        )
    tanggal_pos_set = set(tanggal_pos_lengkap)
    tanggal_operasional_tanpa_pos = sorted(
        tanggal_operasional - tanggal_pos_set
    )
    tanggal_pos_tanpa_target = sorted(
        tanggal_pos_set - tanggal_operasional
    ) if tanggal_operasional else []

    audit = pd.DataFrame({
        "Pemeriksaan": [
            "Worksheet harian dengan header POS",
            "Baris produk POS",
            "Kode Stock unik",
            "Nama barang unik",
            "Baris tanpa Kode Stock",
            "Baris Qty negatif",
            "Baris Qty nol",
            "Baris Nilai kosong",
            "Baris Nilai kosong tetapi Qty tidak nol",
            "Kode Stock dengan lebih dari satu nama",
            "Nama barang dengan lebih dari satu Kode Stock",
            "Tanggal operasional tanpa tabel POS",
            "Tanggal POS tanpa target keuangan",
        ],
        "Jumlah": [
            int(df_pos["sheet"].nunique()),
            len(df_pos),
            int(df_valid["kode_stock"].nunique()),
            int(df_pos["nama_barang"].nunique()),
            len(df_tanpa_kode),
            int((df_pos["qty_raw"] < 0).sum()),
            int((df_pos["qty_raw"] == 0).sum()),
            int(df_pos["nilai_pos"].isna().sum()),
            len(df_nilai_kosong_qty_aktif),
            len(kode_banyak_nama),
            len(nama_banyak_kode),
            len(tanggal_operasional_tanpa_pos),
            len(tanggal_pos_tanpa_target),
        ],
    })

    # STEP 4H: daily panel. Missing SKU on a complete POS date -> 0
    # as the notebook's explicit assumption; negative Qty excluded from demand.
    daftar_kode = sorted(df_valid["kode_stock"].dropna().unique())
    pos_harian = (
        df_valid.groupby(["tanggal", "kode_stock"], as_index=False)
        .agg(qty_positif=("qty_positif", "sum"))
    )
    sku_daily = (
        pos_harian.pivot(
            index="tanggal", columns="kode_stock", values="qty_positif"
        )
        .reindex(index=tanggal_pos_lengkap, columns=daftar_kode)
        .fillna(0.0)
        .sort_index()
    )
    sku_daily.index.name = "tanggal"
    sku_daily.columns.name = "kode_stock"

    sku_master = (
        df_valid.groupby("kode_stock")
        .agg(
            nama_barang=("nama_barang", _modus),
            golongan=("golongan", _modus),
            jumlah_variasi_nama=("nama_barang", "nunique"),
            jumlah_variasi_golongan=("golongan", "nunique"),
        )
        .reset_index()
    )
    sku_master["status_master"] = np.where(
        (sku_master["jumlah_variasi_nama"] > 1)
        | (sku_master["jumlah_variasi_golongan"] > 1),
        STATUS_MASTER_PERLU_VERIFIKASI,
        STATUS_MASTER_KONSISTEN,
    )

    sku_monthly_qty = sku_daily.groupby(sku_daily.index.to_period("M")).sum().T
    sku_monthly_qty.columns.name = "bulan"

    ringkasan_nilai_sku = (
        df_valid.groupby("kode_stock")
        .agg(
            total_nilai_pos=("nilai_pos", lambda x: x.sum(min_count=1)),
            total_laba_pos=("laba_pos", lambda x: x.sum(min_count=1)),
            hari_tercatat=("tanggal", "nunique"),
        )
        .reset_index()
    )
    frekuensi_sku = (
        (sku_daily > 0).sum(axis=0)
        .rename("hari_dengan_qty_positif")
        .rename_axis("kode_stock")
        .reset_index()
    )
    total_qty_sku = (
        sku_monthly_qty.sum(axis=1)
        .rename("total_qty_positif_jan_agu")
        .rename_axis("kode_stock")
        .reset_index()
    )
    ringkasan_sku = (
        sku_master.merge(ringkasan_nilai_sku, on="kode_stock", how="left")
        .merge(frekuensi_sku, on="kode_stock", how="left")
        .merge(total_qty_sku, on="kode_stock", how="left")
    )

    # STEP 17B: top lists use their own units, not Qty cross-SKU.
    produk_frekuensi = (
        ringkasan_sku.sort_values(
            "hari_dengan_qty_positif", ascending=False
        ).head(10).copy()
    )
    produk_nilai = (
        ringkasan_sku.dropna(subset=["total_nilai_pos"])
        .sort_values("total_nilai_pos", ascending=False)
        .head(10).copy()
    )
    produk_laba = (
        ringkasan_sku.dropna(subset=["total_laba_pos"])
        .sort_values("total_laba_pos", ascending=False)
        .head(10).copy()
    )

    # STEP 17C: per-SKU trend from first to last observed POS month.
    hasil_tren = []
    for kode in sku_monthly_qty.index:
        seri = sku_monthly_qty.loc[kode]
        nilai_awal = float(seri.iloc[0]) if len(seri) else np.nan
        nilai_akhir = float(seri.iloc[-1]) if len(seri) else np.nan
        if pd.notna(nilai_awal) and nilai_awal != 0:
            perubahan = (nilai_akhir - nilai_awal) / abs(nilai_awal) * 100
        else:
            perubahan = np.nan
        master = sku_master.loc[sku_master["kode_stock"] == kode]
        nama = master["nama_barang"].iloc[0] if len(master) else np.nan
        status = master["status_master"].iloc[0] if len(master) else "Tidak diketahui"
        hasil_tren.append({
            "kode_stock": kode,
            "nama_barang": nama,
            "qty_bulan_pertama": nilai_awal,
            "qty_bulan_terakhir": nilai_akhir,
            "perubahan_qty_pct_awal_ke_akhir": perubahan,
            "hari_dengan_qty_positif": int((sku_daily[kode] > 0).sum()),
            "status_master": status,
        })
    tren_qty_produk = pd.DataFrame(hasil_tren).merge(
        ringkasan_nilai_sku[
            ["kode_stock", "total_nilai_pos", "total_laba_pos"]
        ],
        on="kode_stock",
        how="left",
    )

    # STEP 17D: priority labels compare mean Qty in previous 3 vs latest 3 months.
    bulan_tersedia = list(sku_monthly_qty.columns)
    if len(bulan_tersedia) >= 6:
        bulan_sebelumnya = bulan_tersedia[-6:-3]
        bulan_terbaru = bulan_tersedia[-3:]
        mask_periode_terbaru = sku_daily.index.to_period("M").isin(bulan_terbaru)
        hasil_prioritas = []
        for kode in sku_monthly_qty.index:
            riwayat = sku_monthly_qty.loc[kode]
            qty_sebelumnya = float(riwayat[bulan_sebelumnya].mean())
            qty_terbaru = float(riwayat[bulan_terbaru].mean())
            frekuensi = int(
                (sku_daily.loc[mask_periode_terbaru, kode] > 0).sum()
            )
            if qty_sebelumnya > 0:
                perubahan = (
                    (qty_terbaru - qty_sebelumnya) / qty_sebelumnya * 100
                )
            elif qty_terbaru > 0:
                perubahan = np.nan
            else:
                perubahan = 0.0

            master = sku_master.loc[sku_master["kode_stock"] == kode]
            nama = master["nama_barang"].iloc[0]
            status = master["status_master"].iloc[0]
            hasil_prioritas.append({
                "kode_stock": kode,
                "nama_barang": nama,
                "rata_qty_3_bulan_sebelumnya": qty_sebelumnya,
                "rata_qty_3_bulan_terbaru": qty_terbaru,
                "perubahan_qty_pct": perubahan,
                "hari_terjual_3_bulan_terbaru": frekuensi,
                "status_master": status,
            })
        prioritas_produk = pd.DataFrame(hasil_prioritas)

        batas_frekuensi = prioritas_produk[
            "hari_terjual_3_bulan_terbaru"
        ].quantile(0.75)

        def tentukan_prioritas(row):
            if row["status_master"] != STATUS_MASTER_KONSISTEN:
                return "Perlu verifikasi data produk"
            if row["hari_terjual_3_bulan_terbaru"] >= batas_frekuensi:
                if pd.notna(row["perubahan_qty_pct"]) and row["perubahan_qty_pct"] > 10:
                    return "Prioritas tinggi"
                if pd.notna(row["perubahan_qty_pct"]) and row["perubahan_qty_pct"] < -10:
                    return "Perlu evaluasi pembelian"
                return "Pertahankan pemantauan stok"
            if pd.notna(row["perubahan_qty_pct"]) and row["perubahan_qty_pct"] > 10:
                return "Pantau peningkatan permintaan"
            return "Prioritas reguler"

        prioritas_produk["rekomendasi"] = prioritas_produk.apply(
            tentukan_prioritas, axis=1
        )
        urutan = {
            "Prioritas tinggi": 1,
            "Pantau peningkatan permintaan": 2,
            "Pertahankan pemantauan stok": 3,
            "Perlu evaluasi pembelian": 4,
            "Perlu verifikasi data produk": 5,
            "Prioritas reguler": 6,
        }
        prioritas_produk["urutan"] = prioritas_produk["rekomendasi"].map(urutan)
        prioritas_produk = (
            prioritas_produk.sort_values(
                ["urutan", "hari_terjual_3_bulan_terbaru"],
                ascending=[True, False],
            ).drop(columns="urutan")
        )

        # STEP 17E: ranking candidates and weights exactly as notebook.
        ranking = prioritas_produk.loc[
            prioritas_produk["status_master"].eq(STATUS_MASTER_KONSISTEN)
            & prioritas_produk["perubahan_qty_pct"].notna()
            & (prioritas_produk["rata_qty_3_bulan_terbaru"] > 0)
            & (prioritas_produk["perubahan_qty_pct"] > 0)
        ].copy()
        ranking["rank_frekuensi"] = ranking[
            "hari_terjual_3_bulan_terbaru"
        ].rank(ascending=False, pct=True)
        ranking["rank_qty"] = ranking[
            "rata_qty_3_bulan_terbaru"
        ].rank(ascending=False, pct=True)
        ranking["rank_tren"] = ranking[
            "perubahan_qty_pct"
        ].rank(ascending=False, pct=True)
        ranking["skor_prioritas"] = (
            0.4 * ranking["rank_frekuensi"]
            + 0.3 * ranking["rank_qty"]
            + 0.3 * ranking["rank_tren"]
        )
        ranking = ranking.sort_values("skor_prioritas", ascending=True)
        ranking["indeks_prioritas"] = (1 - ranking["skor_prioritas"]) * 100
        ranking["interpretasi"] = ranking["perubahan_qty_pct"].apply(
            lambda x: (
                "Permintaan meningkat tajam. Prioritaskan pemeriksaan stok dan pertimbangkan penambahan pembelian."
                if x >= 50 else
                "Permintaan meningkat. Pantau ketersediaan dan evaluasi kebutuhan pembelian."
                if x > 10 else
                "Permintaan relatif stabil. Pertahankan pemantauan persediaan."
                if x >= -10 else
                "Permintaan menurun. Evaluasi pembelian agar tidak berlebihan."
            )
        )
        top_10_prioritas = ranking.head(10).copy()
        periode = {
            "bulan_sebelumnya": [str(x) for x in bulan_sebelumnya],
            "bulan_terbaru": [str(x) for x in bulan_terbaru],
            "batas_frekuensi_persentil_75": float(batas_frekuensi),
        }
    else:
        prioritas_produk = pd.DataFrame()
        ranking = pd.DataFrame()
        top_10_prioritas = pd.DataFrame()
        periode = {
            "peringatan": "Minimal diperlukan 6 bulan data POS untuk analisis prioritas."
        }

    summary = {
        "baris_pos": int(len(df_pos)),
        "kode_stock_valid": int(df_valid["kode_stock"].nunique()),
        "nama_barang_unik": int(df_pos["nama_barang"].nunique()),
        "baris_tanpa_kode_stock": int(len(df_tanpa_kode)),
        "baris_qty_negatif": int(len(df_qty_negatif)),
        "jumlah_produk_master_perlu_verifikasi": int(
            (sku_master["status_master"] != STATUS_MASTER_KONSISTEN).sum()
        ),
        "jumlah_prioritas_tinggi": (
            int((prioritas_produk["rekomendasi"] == "Prioritas tinggi").sum())
            if not prioritas_produk.empty else 0
        ),
        "jumlah_kandidat_ranking": int(len(ranking)),
    }

    return {
        "pos": df_pos,
        "audit": audit,
        "baris_tanpa_kode": df_tanpa_kode,
        "baris_qty_negatif": df_qty_negatif,
        "baris_nilai_kosong_qty_aktif": df_nilai_kosong_qty_aktif,
        "kode_dengan_banyak_nama": kode_banyak_nama.rename("jumlah_nama").to_frame(),
        "nama_dengan_banyak_kode": nama_banyak_kode.rename("jumlah_kode").to_frame(),
        "sku_master": sku_master,
        "sku_daily": sku_daily,
        "sku_monthly_qty": sku_monthly_qty,
        "ringkasan_sku": ringkasan_sku,
        "tren_qty_produk": tren_qty_produk,
        "produk_frekuensi_tertinggi": produk_frekuensi,
        "produk_nilai_tertinggi": produk_nilai,
        "produk_laba_tertinggi": produk_laba,
        "prioritas_produk": prioritas_produk,
        "ranking_prioritas": ranking,
        "top_10_prioritas": top_10_prioritas,
        "periode": periode,
        "summary": summary,
    }
