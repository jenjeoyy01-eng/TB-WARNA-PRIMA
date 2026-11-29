from __future__ import annotations
from textwrap import dedent

import tempfile
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from auth import wajib_login, tombol_logout

from src.data_loader import load_dataset
from src.forecasting import run_experiment, forecast_with_fixed_ses
from src.pos_analysis import analyze_pos
from src.database import (
    init_database,
    save_uploaded_workbook,
    get_latest_upload,
    list_upload_history,
    delete_uploaded_workbook,
    save_monthly_dataset,
    get_monthly_datasets,
    save_dataset_months,
    combine_monthly_datasets,
    delete_upload_and_rebuild,
)

# ---------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "tb_warna_prima.db"
SES_ALPHA = 0.1
DASHBOARD_OPERATING_DAYS = 30

st.set_page_config(
    page_title="TB Warna Prima | Analisis Pendapatan & POS",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)
wajib_login()
# Tema visual ringan: tetap memakai komponen native Streamlit.
st.markdown(
    """
    <style>
    :root {
        --primary-color: #176b50;
        --background-color: #f2f6f4;
        --secondary-background-color: #ffffff;
        --text-color: #18352d;
        --green-dark: #10352d;
        --green: #176b50;
        --green-soft: #eaf4ee;
        --lime: #b8e56b;
        --orange: #e58b36;
        --red: #d45d50;
        --muted: #71847b;
        --line: #e4ece7;
    }

    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background: #f2f6f4;
    }
    [data-testid="stHeader"] {
        background: rgba(242,246,244,.94);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1500px;
        padding: 4rem 2.1rem 3.2rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10352d 0%, #123d32 100%);
        border-right: 1px solid #214d40;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.55rem;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small {
        color: #eef6f1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #9fc4b4 !important;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        margin-bottom: .55rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: .42rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        padding: .72rem .8rem;
        border-radius: 13px;
        border: 1px solid transparent;
        transition: background .16s ease, border .16s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background: rgba(255,255,255,.08);
        border-color: rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: #204d40;
        border-color: rgba(184,229,107,.42);
        box-shadow: inset 3px 0 0 #b8e56b;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(221,240,229,.22);
        margin: 1.25rem 0;
    }

    /* Typography and section rhythm */
    h1 {
        color: #10352d;
        font-size: clamp(1.8rem, 2.5vw, 2.45rem);
        font-weight: 800;
        letter-spacing: -.045em;
        margin-bottom: .25rem;
    }
    h2, h3 {
        color: #163d32;
        letter-spacing: -.025em;
        font-weight: 750;
    }
    [data-testid="stCaptionContainer"] {
        color: #71847b;
    }
    [data-testid="stMarkdownContainer"] p {
        line-height: 1.6;
    }
    .page-kicker {
    color: #176b50 !important;
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .10em;
    text-transform: uppercase;
    margin-bottom: .65rem;
    line-height: 1.6;
    opacity: 1 !important;
    visibility: visible !important;
    }
    .section-subtitle {
        color: #71847b;
        font-size: .9rem;
        margin-top: -.25rem;
        margin-bottom: 1rem;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5ece8;
        border-radius: 20px;
        padding: 1.05rem 1.15rem;
        min-height: 126px;
        box-shadow: 0 8px 25px rgba(16,53,45,.045);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(16,53,45,.075);
    }
    [data-testid="stMetricLabel"] {
        color: #71847b;
        font-size: .82rem;
        font-weight: 650;
    }
    [data-testid="stMetricValue"] {
        color: #17372e;
        font-size: clamp(1.18rem, 1.8vw, 1.85rem);
        font-weight: 800;
        letter-spacing: -.035em;
    }
    [data-testid="stMetricDelta"] {
        font-size: .78rem;
        font-weight: 700;
    }

    /* Charts, tables and containers */
    [data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #e7eeea;
        border-radius: 20px;
        padding: .65rem .65rem .25rem;
        box-shadow: 0 8px 25px rgba(16,53,45,.04);
    }
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid #e4ece7;
        border-radius: 14px;
        overflow: hidden;
        background: #ffffff;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e4ece7 !important;
        border-radius: 18px !important;
        background: #ffffff;
        box-shadow: 0 7px 22px rgba(16,53,45,.035);
    }
    div[data-testid="stExpander"] {
        border: 1px solid #e4ece7;
        border-radius: 14px;
        background: rgba(255,255,255,.86);
    }
    [data-testid="stTabs"] button {
        font-weight: 650;
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: .4rem;
        border-bottom: 1px solid #e4ece7;
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        border-radius: 11px 11px 0 0;
        padding: .62rem .9rem;
        background: #eaf1ed;
    }
    [data-testid="stTabs"] [aria-selected="true"] {
        color: #176b50;
        background: #ffffff;
        border-bottom: 2px solid #176b50;
    }

    /* Controls */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 11px;
        min-height: 2.55rem;
        font-weight: 700;
        border: 1px solid #176b50;
        transition: all .16s ease;
    }
    .stButton > button[kind="primary"] {
        background: #176b50;
        color: #ffffff;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #103f31;
        color: #103f31;
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(23,107,80,.12);
    }
    [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input {
        border-radius: 11px;
        border-color: #dce7e0;
        background: #ffffff;
    }
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #b9d0c3;
        border-radius: 16px;
        background: #fbfdfb;
    }
    [data-testid="stAlert"] {
        border-radius: 14px;
        border-width: 1px;
    }
    hr {
        border-color: #e4ece7;
        margin: 1.45rem 0;
    }

    /* Custom dashboard blocks */
    .forecast-panel {
        height: 100%;
        min-height: 405px;
        padding: 1.65rem;
        border-radius: 22px;
        color: #eff8f2;
        background:
            radial-gradient(circle at 95% 8%, rgba(184,229,107,.15) 0, rgba(184,229,107,0) 31%),
            linear-gradient(145deg, #10352d 0%, #164b3b 100%);
        box-shadow: 0 12px 30px rgba(16,53,45,.13);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .forecast-eyebrow {
        color: #b8dfc7;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .forecast-value {
        color: #ffffff;
        font-size: clamp(1.75rem, 2.5vw, 2.35rem);
        font-weight: 850;
        line-height: 1.15;
        letter-spacing: -.045em;
        margin: 1.2rem 0 .55rem;
        overflow-wrap: anywhere;
    }
    .forecast-month {
        color: #d3e8dc;
        font-size: .9rem;
        line-height: 1.5;
    }
    .forecast-divider {
        border-top: 1px solid rgba(225,244,233,.2);
        margin: 1.3rem 0;
    }
    .forecast-meta {
        display: flex;
        justify-content: space-between;
        gap: .7rem;
        color: #c8e0d3;
        font-size: .82rem;
        padding: .28rem 0;
    }
    .forecast-meta strong {
        color: #ffffff;
        text-align: right;
    }
    .forecast-note {
        background: rgba(255,255,255,.075);
        border: 1px solid rgba(255,255,255,.1);
        border-radius: 13px;
        color: #d8eae0;
        padding: .9rem;
        margin-top: 1.15rem;
        font-size: .78rem;
        line-height: 1.55;
    }
    .panel-heading {
        color: #17372e;
        font-size: 1.02rem;
        font-weight: 800;
        margin-bottom: .18rem;
    }
    .panel-caption {
        color: #71847b;
        font-size: .78rem;
        margin-bottom: 1.1rem;
    }
    .trend-panel, .dataset-panel {
        background: #ffffff;
        border: 1px solid #e5ece8;
        border-radius: 20px;
        padding: 1.35rem 1.45rem;
        height: 100%;
        box-shadow: 0 8px 25px rgba(16,53,45,.04);
    }
    .trend-row {
        margin: .75rem 0 .95rem;
    }
    .trend-row-head {
        display: flex;
        justify-content: space-between;
        gap: .8rem;
        color: #657a70;
        font-size: .78rem;
        margin-bottom: .38rem;
    }
    .trend-row-head strong {
        font-weight: 800;
    }
    .trend-track {
        width: 100%;
        height: 7px;
        border-radius: 99px;
        background: #edf2ef;
        overflow: hidden;
    }
    .trend-fill {
        height: 100%;
        border-radius: 99px;
    }
    .trend-fill.positive {
        background: linear-gradient(90deg, #287b59, #a9d95c);
    }
    .trend-fill.negative {
        background: linear-gradient(90deg, #d05b50, #efaa9d);
    }
    .trend-positive { color: #176b50; }
    .trend-negative { color: #d45d50; }
    .dataset-stat-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0,1fr));
        gap: .65rem;
    }
    .dataset-stat {
        background: #f6f9f7;
        border: 1px solid #e8efeb;
        border-radius: 14px;
        padding: .9rem .8rem;
        min-height: 112px;
    }
    .dataset-stat-label {
        color: #71847b;
        font-size: .7rem;
        line-height: 1.4;
        min-height: 2rem;
    }
    .dataset-stat-value {
        color: #17372e;
        font-size: 1.35rem;
        font-weight: 850;
        margin-top: .35rem;
    }
    .dataset-stat-note {
        color: #82938b;
        font-size: .66rem;
        line-height: 1.35;
        margin-top: .22rem;
    }
    .planning-panel {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        background: #fff8ef;
        border: 1px solid #f3dfc3;
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        margin-top: .2rem;
    }
    .planning-icon {
        flex: 0 0 2.5rem;
        width: 2.5rem;
        height: 2.5rem;
        display: grid;
        place-items: center;
        border-radius: 12px;
        background: #ffffff;
        color: #a8661f;
        font-size: 1.2rem;
        font-weight: 800;
    }
    .planning-title {
        color: #86551f;
        font-size: .9rem;
        font-weight: 850;
        margin-bottom: .2rem;
    }
    .planning-copy {
        color: #866a4d;
        font-size: .8rem;
        line-height: 1.55;
    }
    .empty-hero {
        background: linear-gradient(135deg, #ffffff 0%, #edf6f0 100%);
        border: 1px solid #e1ece5;
        border-radius: 24px;
        padding: 2.3rem;
        box-shadow: 0 12px 32px rgba(16,53,45,.05);
    }
    .empty-kicker {
        color: #176b50;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .empty-title {
        color: #10352d;
        font-size: clamp(1.5rem, 2.5vw, 2.15rem);
        font-weight: 850;
        line-height: 1.2;
        margin: .65rem 0;
    }
    .empty-copy {
        color: #71847b;
        max-width: 700px;
        line-height: 1.7;
        font-size: .92rem;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: .8rem;
        padding: .15rem 0 1.35rem;
    }
    .brand-mark {
        width: 3rem;
        height: 3rem;
        flex: 0 0 3rem;
        display: grid;
        place-items: center;
        border-radius: 15px;
        background: linear-gradient(145deg, #c7ed83, #68b77d);
        color: #12392e;
        font-size: 1.35rem;
        font-weight: 900;
        box-shadow: 0 6px 16px rgba(0,0,0,.13);
    }
    .brand-name {
        color: #ffffff;
        font-size: 1.02rem;
        font-weight: 850;
        letter-spacing: .035em;
    }
    .brand-subtitle {
        color: #b8d4c6;
        font-size: .75rem;
        margin-top: .12rem;
    }
    .sidebar-section-label {
        color: #8fb7a5;
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .14em;
        margin: .35rem 0 .55rem;
    }
    .sidebar-note {
        background: rgba(255,255,255,.065);
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 15px;
        padding: .9rem;
        color: #c9dfd3;
        font-size: .74rem;
        line-height: 1.55;
        margin-top: .6rem;
    }
    .sidebar-note strong {
        color: #ffffff;
        display: block;
        font-size: .82rem;
        margin-bottom: .25rem;
    }

    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem .9rem 2rem;
        }
        .dataset-stat-grid {
            grid-template-columns: repeat(2, minmax(0,1fr));
        }
        .forecast-panel {
            min-height: 330px;
        }
    }

    /* Menjaga warna tulisan tetap jelas */
html {
    color-scheme: light !important;
}

[data-testid="stAppViewContainer"] {
    background-color: #f2f6f4 !important;
    color: #18352d !important;
}

[data-testid="stMain"] {
    color: #18352d !important;
}

/* Tulisan penjelasan */
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color: #526b60 !important;
}

/* Label dan nominal */
[data-testid="stMain"] [data-testid="stMetricLabel"] {
    color: #526b60 !important;
}

[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #17372e !important;
}

/* Semua judul halaman */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #17372e !important;
    opacity: 1 !important;
}

/* Input pencarian */
[data-testid="stMain"] input {
    color: #18352d !important;
}

    /* Perbaikan Dark Mode untuk semua halaman */
    html {
    color-scheme: light !important;
    }

    /* Label pilihan dan input */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
    color: #526b60 !important;
    opacity: 1 !important;
    }
html {
    color-scheme: light !important;
}

/* Label pilihan dan input */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #526b60 !important;
    opacity: 1 !important;
}

/* Kotak pilihan dropdown */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #18352d !important;
    border: 1px solid #d8e5df !important;
}

/* Tulisan pilihan dropdown */
[data-testid="stSelectbox"] [data-baseweb="select"] * {
    color: #18352d !important;
}

/* Latar belakang menu dropdown */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
    background-color: #ffffff !important;
    color: #18352d !important;
}

/* Tulisan setiap pilihan */
[role="option"],
[role="option"] * {
    background-color: #ffffff !important;
    color: #18352d !important;
}

/* Pilihan yang disorot */
[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background-color: #edf5f1 !important;
    color: #18352d !important;
}

/* Input angka */
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #18352d !important;
}


</style>
    """,
    unsafe_allow_html=True,
)

init_database(DB_PATH)


# ---------------------------------------------------------------------
# PEMBACAAN DATA DAN CACHE
# ---------------------------------------------------------------------

@st.cache_data(show_spinner="Membaca worksheet Excel...")
def load_dataset_from_bytes(
    file_bytes: bytes,
    filename: str = "dataset.xlsx"
) -> dict:
    """Baca workbook XLS/XLSX tanpa mengubah file sumber."""

    suffix = Path(filename).suffix.lower()

    if suffix not in [".xls", ".xlsx"]:
        raise ValueError("Format harus .xls atau .xlsx.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_file.write(file_bytes)
            temp_path = Path(temp_file.name)

        return load_dataset(temp_path)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


@st.cache_data(show_spinner="Menyiapkan analisis POS...")
def get_pos_analysis(pos: pd.DataFrame, financial_all: pd.DataFrame) -> dict:
    return analyze_pos(pos, financial_all)


@st.cache_data(show_spinner="Menghitung prediksi SES...")
def get_fixed_ses_forecast(
    financial: pd.DataFrame,
    target_month: str,
    operating_days: int,
    alpha: float = SES_ALPHA,
) -> dict:
    return forecast_with_fixed_ses(
        financial,
        target_month=target_month,
        operating_days=operating_days,
        alpha=alpha,
    )


@st.cache_data(show_spinner="Menyiapkan evaluasi eksperimen...")
def get_experiment_evaluation(
    financial: pd.DataFrame,
    target_month: str,
    operating_days: int,
) -> dict:
    return run_experiment(
        financial,
        target_month=target_month,
        operating_days=operating_days,
    )



def get_current_dataset():
    """
    Mengambil dataset kumulatif dari SQLite.
    Jika belum ada dataset bulanan, gunakan upload
    terakhir sebagai sumber sementara.
    """

    latest = get_latest_upload(DB_PATH)
    monthly_records = get_monthly_datasets(DB_PATH)

    # Prioritaskan dataset bulanan kumulatif.
    if monthly_records:
        dataset = combine_monthly_datasets(DB_PATH)

        if latest is not None:
            source_name = latest["filename"]
        else:
            source_name = (
                f"Dataset kumulatif ({len(monthly_records)} bulan)"
            )

        source_type = (
            f"Database SQLite · {len(monthly_records)} bulan kumulatif"
        )

        return dataset, source_name, source_type

    # Fallback untuk upload lama yang belum masuk database bulanan.
    if latest is None:
        return None, None, None

    dataset = load_dataset_from_bytes(
        latest["file_content"],
        latest["filename"],
    )

    return dataset, latest["filename"], "Database SQLite"


# ---------------------------------------------------------------------
# FORMAT DAN AGREGASI
# ---------------------------------------------------------------------
def format_rupiah(value) -> str:
    if pd.isna(value):
        return "—"
    return f"Rp{float(value):,.0f}".replace(",", ".")


def format_rupiah_decimal(value) -> str:
    if pd.isna(value):
        return "—"
    formatted = f"{float(value):,.2f}"
    formatted = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"Rp{formatted}"

def format_rupiah_compact(value) -> str:
    """Menampilkan nominal Rupiah lengkap tanpa singkatan."""
    if pd.isna(value):
        return "—"

    formatted = f"{float(value):,.0f}".replace(",", ".")
    return f"Rp{formatted}"


def format_angka(value, decimals: int = 2) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def bulan_label(period) -> str:
    nama_bulan = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember",
    ]
    p = pd.Period(period, freq="M")
    return f"{nama_bulan[p.month - 1]} {p.year}"


def monthly_financial(financial: pd.DataFrame) -> pd.DataFrame:
    df = financial.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["month"] = df["date"].dt.to_period("M")
    result = (
        df.groupby("month", as_index=False)
        .agg(
            pendapatan_bersih=("net", lambda x: x.sum(min_count=1)),
            jumlah_hari_data=("date", "nunique"),
        )
        .sort_values("month")
    )
    result["tahun"] = result["month"].dt.year
    result["bulan"] = result["month"].astype(str)
    result["label_bulan"] = result["month"].map(bulan_label)
    return result


def monthly_financial_components(financial_all: pd.DataFrame) -> pd.DataFrame:
    """Agregasi komponen keuangan mengikuti STEP 17B notebook final."""
    df = financial_all.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["month"] = df["date"].dt.to_period("M")

    # Nol hanya untuk hari tanpa baris Laba Piutang Terbayar yang tercatat.
    # Ini bukan pernyataan bahwa saldo piutang perusahaan bernilai nol.
    found = df["paid_ar_row_found"].fillna(False).astype(bool)
    df["paid_ar_tercatat"] = pd.to_numeric(df["paid_ar"], errors="coerce").where(found, 0.0)

    result = (
        df.groupby("month")
        .agg(
            hari_operasional=("net", "count"),
            pendapatan_bruto=("gross", lambda x: x.sum(min_count=1)),
            laba_piutang_terbayar_tercatat=("paid_ar_tercatat", "sum"),
            total_pengeluaran=("expense", lambda x: x.sum(min_count=1)),
            pendapatan_bersih=("net", lambda x: x.sum(min_count=1)),
            hari_dengan_piutang_tercatat=("paid_ar_row_found", "sum"),
        )
        .reset_index()
        .sort_values("month")
    )
    result["bulan"] = result["month"].astype(str)
    result["label_bulan"] = result["month"].map(bulan_label)
    result["rasio_pengeluaran_terhadap_bruto_pct"] = np.where(
        result["pendapatan_bruto"] > 0,
        result["total_pengeluaran"] / result["pendapatan_bruto"] * 100,
        np.nan,
    )
    return result


def rupiah_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(format_rupiah)
    return out


def format_rupiah_ringkas(value) -> str:
    """Label singkat untuk grafik; nilai lengkap tetap tersedia saat hover."""
    if pd.isna(value):
        return "—"
    value = float(value)
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"Rp{value / 1_000_000_000:.1f} M"
    if absolute >= 1_000_000:
        return f"Rp{value / 1_000_000:.1f} jt"
    if absolute >= 1_000:
        return f"Rp{value / 1_000:.0f} rb"
    return f"Rp{value:,.0f}".replace(",", ".")


def apply_chart_layout(fig, height: int = 410):
    """Gaya grafik konsisten: bersih, ringan, dan mudah dibaca."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12, color="#405248"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=24, t=28, b=18),
        height=height,
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor="#dce8df",
            font=dict(color="#20352c", size=12),
        ),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )
    fig.update_xaxes(
        showline=False,
        zeroline=False,
        showgrid=False,
        automargin=True,
        tickfont=dict(color="#64766c"),
    )
    fig.update_yaxes(
        showline=False,
        zeroline=False,
        showgrid=True,
        gridcolor="#e9efeb",
        automargin=True,
        tickfont=dict(color="#64766c"),
    )
    return fig


def make_pos_bar_chart(
    frame: pd.DataFrame,
    value_column: str,
    axis_title: str,
    color: str,
    money: bool = False,
):
    """Grafik batang horizontal untuk membandingkan produk pada satu satuan."""
    chart = frame.copy()
    chart[value_column] = pd.to_numeric(chart[value_column], errors="coerce")
    chart = chart.dropna(subset=[value_column]).sort_values(value_column, ascending=True)

    if chart.empty:
        return None

    values = chart[value_column].astype(float).tolist()
    names = chart["nama_barang"].astype(str).tolist()
    if money:
        labels = [format_rupiah_ringkas(value) for value in values]
        hover = "Nilai: Rp%{x:,.0f}<extra></extra>"
    else:
        labels = [f"{value:.0f} hari" for value in values]
        hover = "Jumlah: %{x:.0f} hari<extra></extra>"

    minimum = min(values) if values else 0
    maximum = max(values) if values else 0
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(
                color=color,
                line=dict(color="#ffffff", width=1.2),
            ),
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=values,
            hovertemplate="%{y}<br>" + hover,
        )
    )
    apply_chart_layout(fig, height=max(390, 38 * len(chart) + 80))
    fig.update_layout(
        showlegend=False,
        bargap=0.34,
        margin=dict(l=12, r=92 if money else 64, t=18, b=20),
        uniformtext_minsize=10,
        uniformtext_mode="hide",
    )
    fig.update_xaxes(
        title=axis_title,
        range=[
            min(0, minimum * 1.15),
            maximum * 1.23 if maximum > 0 else 1,
        ],
        showgrid=True,
        gridcolor="#e9efeb",
    )
    fig.update_yaxes(title=None, showgrid=False)
    return fig


# ---------------------------------------------------------------------
# HALAMAN 1 — DASHBOARD
# ---------------------------------------------------------------------
def show_dashboard(dataset: dict, source_name: str, source_type: str):
    st.markdown('<div class="page-kicker">TB WARNA PRIMA · SUKOHARJO</div>', unsafe_allow_html=True)
    st.title("Dashboard Pendapatan")
    st.caption(
        "Pantau pendapatan bersih, perubahan bulanan, aktivitas penjualan, "
        "dan perkiraan pendapatan untuk periode berikutnya."
    )

    financial = dataset["financial"]
    pos = dataset["pos"]
    summary = dataset["summary"]
    monthly = monthly_financial(financial)

    if monthly.empty:
        st.warning("Belum ada data Pendapatan Bersih yang dapat ditampilkan.")
        return

    latest_month = monthly.iloc[-1]
    latest_period = monthly["month"].max()
    target_period = latest_period + 1
    target_month = str(target_period)

    total_net = financial["net"].sum(min_count=1)
    average_month = monthly["pendapatan_bersih"].mean()
    latest_net = float(latest_month["pendapatan_bersih"])
    sku_count = pos["kode_stock"].dropna().nunique() if not pos.empty else 0

    change_pct = np.nan
    if len(monthly) >= 2:
        previous_net = monthly.iloc[-2]["pendapatan_bersih"]
        if pd.notna(previous_net) and float(previous_net) != 0:
            change_pct = (latest_net - float(previous_net)) / abs(float(previous_net)) * 100

    st.markdown('<div class="section-subtitle">Ringkasan usaha</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Pendapatan Bersih",
        format_rupiah_compact(total_net),
        help="Akumulasi Pendapatan Bersih dari seluruh observasi valid pada dataset.",
    )
    k2.metric(
        "Rata-rata per Bulan",
        format_rupiah_compact(average_month),
        help="Rata-rata nilai Pendapatan Bersih dari bulan yang memiliki data.",
    )
    k3.metric(
        "Pendapatan Bulan Terakhir",
        format_rupiah_compact(latest_net),
        help=f"Data terakhir: {bulan_label(latest_month['month'])}.",
    )
    change_display = (
    f"{change_pct:+.1f}%"
    if pd.notna(change_pct)
    else "—"
    )

    if pd.isna(change_pct):
        change_color = "#71847b"
    elif change_pct < 0:
        change_color = "#d45d50"
    else:
        change_color = "#176b50"

    k4.markdown(
        dedent(f"""
        <div style="
            background: #ffffff;
            border: 1px solid #e5ece8;
            border-radius: 20px;
            padding: 1.05rem 1.15rem;
            min-height: 126px;
            box-shadow: 0 8px 25px rgba(16,53,45,.045);
        ">
            <div style="
                color: #71847b;
                font-size: .82rem;
                font-weight: 650;
                margin-bottom: .6rem;
            ">
                Perubahan Bulanan
                <span title="Perbandingan pendapatan bersih bulan terakhir dengan bulan sebelumnya.">
                    ⓘ
                </span>
            </div>
            <div style="
                color: {change_color};
                font-family: inherit;
                font-size: clamp(1.5rem, 2vw, 2rem);
                font-weight: 850;
                letter-spacing: -.04em;
                line-height: 1.2;
            ">
                {change_display}
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    forecast = get_fixed_ses_forecast(
        financial,
        target_month=target_month,
        operating_days=DASHBOARD_OPERATING_DAYS,
        alpha=SES_ALPHA,
    )

    st.markdown('<div class="section-subtitle">Ringkasan tren dan simulasi forecast</div>', unsafe_allow_html=True)
    chart_col, forecast_col = st.columns([1.9, 1], gap="large")

    with chart_col:
        st.markdown("### Tren pendapatan bersih")
        st.caption("Total pendapatan per bulan · rupiah")
        chart_monthly = monthly.tail(12).copy()
        labels = chart_monthly["label_bulan"].tolist()
        actual_values = chart_monthly["pendapatan_bersih"].astype(float).tolist()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=[value / 1_000_000 for value in actual_values],
                mode="lines+markers",
                name="Aktual",
                line=dict(color="#176b50", width=3.5),
                marker=dict(
                    color="#ffffff",
                    size=9,
                    line=dict(color="#176b50", width=3),
                ),
                customdata=actual_values,
                hovertemplate="%{x}<br>Pendapatan aktual: Rp%{customdata:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[labels[-1], bulan_label(target_period)],
                y=[
                    actual_values[-1] / 1_000_000,
                    float(forecast["predicted_monthly"]) / 1_000_000,
                ],
                mode="lines+markers",
                name="Forecast SES",
                line=dict(color="#e58b36", width=3, dash="dash"),
                marker=dict(
                    color="#ffffff",
                    size=10,
                    line=dict(color="#e58b36", width=3),
                ),
                customdata=[
                    actual_values[-1],
                    float(forecast["predicted_monthly"]),
                ],
                hovertemplate="%{x}<br>Nilai: Rp%{customdata:,.0f}<extra></extra>",
            )
        )
        apply_chart_layout(fig, height=390)
        fig.update_layout(
            hovermode="x unified",
            margin=dict(l=18, r=22, t=28, b=48),
            legend=dict(
                title_text="",
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )
        fig.update_xaxes(title=None, tickangle=-12, showgrid=False)
        fig.update_yaxes(
            title="Juta Rupiah",
            tickformat=".0f",
            showgrid=True,
            gridcolor="#edf1ee",
        )
        st.plotly_chart(fig, use_container_width=True)

    with forecast_col:
        st.markdown(
            f"""
            <div class="forecast-panel">
                <div>
                    <div class="forecast-eyebrow">Simulasi forecast berikutnya</div>
                    <div class="forecast-value">{format_rupiah_compact(forecast['predicted_monthly'])}</div>
                    <div class="forecast-month">{bulan_label(target_period)} · berdasarkan data sampai {bulan_label(latest_period)}</div>
                    <div class="forecast-divider"></div>
                    <div class="forecast-meta"><span>Metode</span><strong>SES · α = 0,1</strong></div>
                    <div class="forecast-meta"><span>Data terakhir</span><strong>{format_rupiah_compact(latest_net)}</strong></div>
                    <div class="forecast-meta"><span>Asumsi operasional</span><strong>{DASHBOARD_OPERATING_DAYS} hari</strong></div>
                </div>
                <div class="forecast-note">
                    Prediksi dihitung dari seluruh observasi Pendapatan Bersih yang tersedia.
                    Nilai ini merupakan estimasi untuk membantu perencanaan, bukan pendapatan aktual.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    trend_col, data_col = st.columns([1, 1], gap="large")

    with trend_col:
        trend_rows = monthly.copy()
        trend_rows["perubahan_pct"] = trend_rows["pendapatan_bersih"].pct_change() * 100
        trend_html = []
        for _, row in trend_rows.iloc[1:].iterrows():
            pct = row["perubahan_pct"]
            if pd.isna(pct):
                continue
            positive = pct >= 0
            width = min(abs(float(pct)), 100)
            trend_class = "positive" if positive else "negative"
            text_class = "trend-positive" if positive else "trend-negative"
            sign = "+" if positive else ""
            # HTML dibuat satu baris agar parser Markdown Streamlit tidak
            # menganggap indentasi sebagai blok kode.
            trend_html.append(
                f'<div class="trend-row">'
                f'<div class="trend-row-head">'
                f'<span>{row["label_bulan"]}</span>'
                f'<strong class="{text_class}">{sign}{pct:.1f}%</strong>'
                f'</div>'
                f'<div class="trend-track">'
                f'<div class="trend-fill {trend_class}" style="width:{width:.1f}%"></div>'
                f'</div>'
                f'</div>'
            )
        trend_content = "".join(trend_html) or (
            '<div class="panel-caption">Belum tersedia bulan pembanding untuk menghitung perubahan.</div>'
        )
        trend_panel_html = (
            '<div class="trend-panel">'
            '<div class="panel-heading">Perubahan pendapatan bulanan</div>'
            '<div class="panel-caption">Persentase perubahan dibanding bulan sebelumnya</div>'
            f'{trend_content}'
            '</div>'
        )
        st.markdown(trend_panel_html, unsafe_allow_html=True)

    with data_col:
        safe_source_name = escape(str(source_name))
        date_series = pd.to_datetime(financial["date"], errors="coerce").dropna()
        date_count = int(date_series.nunique())
        if len(date_series):
            date_range = (
                f"{date_series.min():%b %Y} – {date_series.max():%b %Y}"
            )
        else:
            date_range = "Periode tidak tersedia"

        stats = [
            ("Jumlah tanggal", f"{date_count:,}".replace(",", "."), date_range),
            ("Baris penjualan POS", f"{len(pos):,}".replace(",", "."), "Catatan pada tabel Analisa POS"),
            ("Kode stok valid", f"{sku_count:,}".replace(",", "."), "Kode Stock yang dapat diidentifikasi"),
            (
                "Qty negatif (audit)",
                f"{summary.get('baris_qty_negatif', 0):,}".replace(",", "."),
                "Perlu pemeriksaan data",
            ),
        ]
        stat_html = "".join(
            f"""
            <div class="dataset-stat">
                <div class="dataset-stat-label">{label}</div>
                <div class="dataset-stat-value">{value}</div>
                <div class="dataset-stat-note">{note}</div>
            </div>
            """
            for label, value, note in stats
        )
        st.markdown(
            f"""
            <div class="dataset-panel">
                <div class="panel-heading">Informasi dataset</div>
                <div class="panel-caption">Ringkasan data yang digunakan pada aplikasi</div>
                <div class="dataset-stat-grid">{stat_html}</div>
                <div class="panel-caption" style="margin: .85rem 0 0 0;">
                    Sumber aktif: <strong>{source_name}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if pd.notna(change_pct) and change_pct < 0:
        planning_title = "Pendapatan menurun"
        planning_copy = (
            "Lakukan pembelian ulang secara lebih selektif dan bertahap. "
            "Prioritaskan produk yang sering tercatat terjual, periksa stok yang masih tersedia, "
            "dan evaluasi barang dengan perputaran rendah melalui menu Analisis POS."
        )
        planning_symbol = "↘"
    elif pd.notna(change_pct) and change_pct > 0:
        planning_title = "Pendapatan meningkat"
        planning_copy = (
            "Pantau ketersediaan produk yang sering tercatat terjual. "
            "Gunakan frekuensi penjualan pada menu Analisis POS sebagai bahan pemeriksaan "
            "sebelum menentukan pembelian ulang."
        )
        planning_symbol = "↗"
    else:
        planning_title = "Pantau tren sebelum menentukan pembelian"
        planning_copy = (
            "Bandingkan pendapatan antarbulan dan periksa frekuensi penjualan produk pada "
            "menu Analisis POS sebelum mengambil keputusan pembelian ulang."
        )
        planning_symbol = "i"

    st.markdown(
        f"""
        <div class="planning-panel">
            <div class="planning-icon">{planning_symbol}</div>
            <div>
                <div class="planning-title">Catatan perencanaan stok · {planning_title}</div>
                <div class="planning-copy">{planning_copy}</div>
                <div class="planning-copy" style="margin-top:.35rem;">
                    Catatan ini merupakan indikasi tren pendapatan, bukan prediksi jumlah stok atau jumlah restock.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Lihat informasi sumber dan pemeriksaan data"):
        info = pd.DataFrame(
            [
                ["Nama file aktif", source_name],
                ["Lokasi sumber", source_type],
                ["Worksheet harian", summary.get("worksheet_harian", "—")],
                ["Worksheet kosong", summary.get("worksheet_kosong", "—")],
                ["Observasi Pendapatan Bersih", summary.get("observasi_pendapatan_bersih", "—")],
                ["Worksheet dengan tabel POS", summary.get("worksheet_dengan_header_pos", "—")],
                ["Kode Stock valid", summary.get("kode_stock_valid", "—")],
                ["Baris Qty negatif (audit)", summary.get("baris_qty_negatif", "—")],
            ],
            columns=["Informasi", "Jumlah / Keterangan"],
        )
        st.dataframe(info, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# HALAMAN 2 — PENDAPATAN BULANAN
# ---------------------------------------------------------------------
def show_monthly_financial(dataset: dict):
    st.title("Pendapatan Bulanan")
    st.caption(
        "Pilih tahun untuk melihat perkembangan Pendapatan Bersih dan rincian "
        "komponen keuangan yang tercatat."
    )

    financial = dataset["financial"]
    monthly = monthly_financial(financial)
    if monthly.empty:
        st.warning("Belum ada data keuangan yang dapat ditampilkan.")
        return

    years = sorted(monthly["tahun"].unique().tolist())
    filter_col, _ = st.columns([1, 3])
    with filter_col:
        selected_year = st.selectbox(
            "Tampilkan tahun",
            years,
            index=len(years) - 1,
            key="monthly_year_filter",
        )
    view = monthly.loc[monthly["tahun"] == selected_year].copy()

    total_year = view["pendapatan_bersih"].sum(min_count=1)
    average_month = view["pendapatan_bersih"].mean()
    best_row = (
        view.loc[view["pendapatan_bersih"].idxmax()]
        if view["pendapatan_bersih"].notna().any()
        else None
    )

    a, b, c = st.columns(3)
    a.metric("Total Pendapatan Bersih", format_rupiah_compact(total_year))
    b.metric("Rata-rata per Bulan", format_rupiah_compact(average_month))
    c.metric(
        "Pendapatan Tertinggi",
        format_rupiah_compact(best_row["pendapatan_bersih"]) if best_row is not None else "—",
        help=bulan_label(best_row["month"]) if best_row is not None else None,
    )

    st.subheader(f"Perkembangan Pendapatan Bersih — {selected_year}")
    values = view["pendapatan_bersih"].astype(float).tolist()
    best_index = (
        int(view["pendapatan_bersih"].to_numpy().argmax())
        if view["pendapatan_bersih"].notna().any()
        else -1
    )
    bar_colors = [
        "#1f6d4e" if i == best_index else "#9fc8b2"
        for i in range(len(view))
    ]
    fig = go.Figure(
        go.Bar(
            x=view["label_bulan"].tolist(),
            y=[value / 1_000_000 for value in values],
            marker=dict(color=bar_colors, line=dict(color="#ffffff", width=1)),
            text=[format_rupiah(value) for value in values],
            textposition="outside",
            cliponaxis=False,
            customdata=values,
            hovertemplate="%{x}<br>Pendapatan Bersih: Rp%{customdata:,.0f}<extra></extra>",
        )
    )
    apply_chart_layout(fig, height=400)
    max_million = max(values) / 1_000_000 if values else 1
    fig.update_layout(
        showlegend=False,
        bargap=0.34,
        margin=dict(l=18, r=24, t=35, b=54),
    )
    fig.update_xaxes(title=None, tickangle=-18, showgrid=False)
    fig.update_yaxes(
        title="Juta Rupiah",
        range=[0, max_million * 1.22 if max_million > 0 else 1],
        tickformat=".0f",
        showgrid=True,
        gridcolor="#e9efeb",
    )
    st.plotly_chart(fig, use_container_width=True)

    table = view[["label_bulan", "jumlah_hari_data", "pendapatan_bersih"]].copy()
    table.columns = ["Bulan", "Hari dengan Data", "Pendapatan Bersih"]
    table["Pendapatan Bersih"] = table["Pendapatan Bersih"].map(format_rupiah)
    with st.expander("Lihat rincian pendapatan per bulan"):
        st.dataframe(table, use_container_width=True, hide_index=True)

    with st.expander("Lihat komponen keuangan"):
        st.caption(
            "Bagian ini memberi konteks historis. Sistem hanya memprediksi "
            "Pendapatan Bersih, bukan memprediksi masing-masing komponen."
        )
        components = monthly_financial_components(dataset["financial_all"])
        comp_view = components.loc[
            components["month"].dt.year == selected_year
        ].copy()
        if comp_view.empty:
            st.info("Tidak ada komponen keuangan untuk tahun yang dipilih.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Pendapatan Bruto",
                format_rupiah_compact(comp_view["pendapatan_bruto"].sum(min_count=1)),
            )
            c2.metric(
                "Laba Piutang Terbayar (tercatat)",
                format_rupiah_compact(
                    comp_view["laba_piutang_terbayar_tercatat"].sum(min_count=1)
                ),
            )
            c3.metric(
                "Total Pengeluaran",
                format_rupiah_compact(comp_view["total_pengeluaran"].sum(min_count=1)),
            )

            comp_chart = comp_view[
                [
                    "label_bulan",
                    "pendapatan_bruto",
                    "laba_piutang_terbayar_tercatat",
                    "total_pengeluaran",
                ]
            ].melt(
                id_vars="label_bulan",
                var_name="Komponen",
                value_name="Nilai",
            )
            comp_chart["Komponen"] = comp_chart["Komponen"].map(
                {
                    "pendapatan_bruto": "Pendapatan Bruto",
                    "laba_piutang_terbayar_tercatat": "Laba Piutang Terbayar (tercatat)",
                    "total_pengeluaran": "Total Pengeluaran",
                }
            )
            comp_chart["Nilai_juta"] = pd.to_numeric(
                comp_chart["Nilai"], errors="coerce"
            ) / 1_000_000
            fig_comp = px.line(
                comp_chart,
                x="label_bulan",
                y="Nilai_juta",
                color="Komponen",
                markers=True,
                color_discrete_map={
                    "Pendapatan Bruto": "#287a59",
                    "Laba Piutang Terbayar (tercatat)": "#e58a32",
                    "Total Pengeluaran": "#6c8ebf",
                },
                labels={
                    "label_bulan": "Bulan",
                    "Nilai_juta": "Juta Rupiah",
                    "Komponen": "Komponen",
                },
            )
            apply_chart_layout(fig_comp, height=370)
            fig_comp.update_layout(hovermode="x unified")
            fig_comp.update_xaxes(title=None, tickangle=-15, showgrid=False)
            fig_comp.update_yaxes(title="Juta Rupiah", showgrid=True)
            st.plotly_chart(fig_comp, use_container_width=True)

            comp_table = comp_view[
                [
                    "label_bulan",
                    "hari_operasional",
                    "pendapatan_bruto",
                    "laba_piutang_terbayar_tercatat",
                    "total_pengeluaran",
                    "pendapatan_bersih",
                    "rasio_pengeluaran_terhadap_bruto_pct",
                ]
            ].copy()
            comp_table.columns = [
                "Bulan",
                "Hari dengan Pendapatan Bersih",
                "Pendapatan Bruto",
                "Laba Piutang Terbayar (tercatat)",
                "Total Pengeluaran",
                "Pendapatan Bersih",
                "Rasio Pengeluaran/Bruto (%)",
            ]
            for col in [
                "Pendapatan Bruto",
                "Laba Piutang Terbayar (tercatat)",
                "Total Pengeluaran",
                "Pendapatan Bersih",
            ]:
                comp_table[col] = comp_table[col].map(format_rupiah)
            comp_table["Rasio Pengeluaran/Bruto (%)"] = comp_table[
                "Rasio Pengeluaran/Bruto (%)"
            ].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}%")
            st.dataframe(comp_table, use_container_width=True, hide_index=True)
            st.caption(
                "Laba Piutang Terbayar (tercatat) bernilai nol pada hari ketika "
                "baris pembayaran piutang tidak ditemukan. Ini bukan saldo piutang."
            )


# ---------------------------------------------------------------------
# HALAMAN 3 — FORECASTING
# ---------------------------------------------------------------------
def show_forecasting(financial: pd.DataFrame):
    st.title("Perkiraan Pendapatan Bersih")
    st.caption(
        "Tentukan bulan awal dan akhir data yang ingin dipakai. Sistem akan "
        "memperkirakan pendapatan untuk satu bulan setelah periode tersebut."
    )

    monthly = monthly_financial(financial)
    if len(monthly) < 2:
        st.warning("Diperlukan minimal dua bulan data aktual untuk membuat skenario forecasting.")
        return

    available_months = monthly["bulan"].tolist()
    start_options = available_months[:-1]

    col_start, col_end, col_days = st.columns([1, 1, 1])
    with col_start:
        start_month = st.selectbox(
            "Mulai data historis",
            options=start_options,
            index=0,
            key="forecast_start_month",
            help="Bulan sebelum pilihan ini tidak akan digunakan dalam perhitungan.",
        )

    start_period = pd.Period(start_month, freq="M")
    end_options = [
        month for month in available_months
        if pd.Period(month, freq="M") > start_period
    ]

    with col_end:
        end_month = st.selectbox(
            "Bulan akhir data historis",
            options=end_options,
            index=len(end_options) - 1,
            key=f"forecast_end_month_{start_month}",
            help="Hanya bulan setelah bulan awal yang dapat dipilih.",
        )

    with col_days:
        operating_days = st.number_input(
            "Perkiraan hari toko beroperasi",
            min_value=1,
            max_value=31,
            value=30,
            step=1,
            key="forecast_operating_days",
            help=(
                "Asumsi jumlah hari toko beroperasi pada bulan prediksi. "
                "Prediksi bulanan = prediksi harian SES × hari operasional."
            ),
        )

    end_period = pd.Period(end_month, freq="M")
    target_period = end_period + 1
    target_month = str(target_period)

    st.info(
        f"Data historis yang digunakan: **{bulan_label(start_period)} sampai "
        f"{bulan_label(end_period)}**. Bulan yang diperkirakan: **{bulan_label(target_period)}**."
    )

    # Filter dilakukan sebelum pemanggilan model sehingga bulan di luar rentang
    # tidak masuk ke level SES.
    training_data = financial.copy()
    training_data["date"] = pd.to_datetime(training_data["date"], errors="coerce")
    month_index = training_data["date"].dt.to_period("M")
    training_data = training_data.loc[
        month_index.ge(start_period) & month_index.le(end_period)
    ].copy()

    if training_data.empty:
        st.error("Tidak ada observasi keuangan pada rentang historis tersebut.")
        return

    try:
        forecast = get_fixed_ses_forecast(
            training_data,
            target_month=target_month,
            operating_days=int(operating_days),
            alpha=SES_ALPHA,
        )
    except Exception as exc:
        st.error(f"Prediksi tidak dapat dihitung: {exc}")
        return

    # Jika target ada di workbook penuh, skenario ini adalah simulasi historis.
    full_monthly = monthly_financial(financial)
    target_actual = full_monthly.loc[full_monthly["month"] == target_period]

    if target_actual.empty:
        p1, p2 = st.columns([1, 2])
        p1.metric("Bulan yang diperkirakan", bulan_label(target_period))
        p2.metric(
            "Perkiraan Pendapatan Bersih",
            format_rupiah_decimal(forecast["predicted_monthly"]),
        )
        st.info(
            "Bulan target belum memiliki data aktual. Angka ini merupakan perkiraan "
            "untuk membantu perencanaan periode berikutnya."
        )
    else:
        actual_value = float(target_actual.iloc[0]["pendapatan_bersih"])
        difference = forecast["predicted_monthly"] - actual_value
        error_pct = (
            abs(difference) / abs(actual_value) * 100
            if actual_value != 0 else np.nan
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Bulan yang diperkirakan", bulan_label(target_period))
        p2.metric("Hasil perkiraan", format_rupiah_decimal(forecast["predicted_monthly"]))
        p3.metric("Aktual pada dataset", format_rupiah(actual_value))
        st.warning(
            "Bulan target sudah tersedia dalam dataset. Angka prediksi ini adalah "
            "simulasi historis menggunakan data sampai bulan akhir yang dipilih; "
            "data aktual target hanya ditampilkan sebagai pembanding."
        )
        st.caption(
            f"Selisih absolut prediksi terhadap aktual: {format_rupiah(abs(difference))} "
            f"({error_pct:.2f}% dari aktual)." if pd.notna(error_pct)
            else f"Selisih prediksi terhadap aktual: {format_rupiah(abs(difference))}."
        )

    st.caption(
        f"Perhitungan menggunakan SES dengan alpha 0,1 sesuai hasil eksperimen. "
        f"Data yang digunakan: {forecast['training_observations']} catatan harian. "
        f"Perkiraan harian: {format_rupiah_decimal(forecast['predicted_daily'])}; "
        f"hari operasional: {int(operating_days)}."
    )

    # Grafik hanya menampilkan rentang historis terpilih dan satu bulan target.
    history_monthly = monthly.loc[
        monthly["month"].ge(start_period) & monthly["month"].le(end_period)
    ].copy()
    fig = go.Figure()
    actual_values = history_monthly["pendapatan_bersih"].astype(float).tolist()
    fig.add_trace(
        go.Scatter(
            x=history_monthly["label_bulan"],
            y=[value / 1_000_000 for value in actual_values],
            mode="lines+markers",
            name="Pendapatan aktual",
            line=dict(color="#287a59", width=3.5),
            marker=dict(size=9, color="#287a59", line=dict(color="#ffffff", width=1.5)),
            customdata=actual_values,
            hovertemplate="%{x}<br>Aktual: Rp%{customdata:,.0f}<extra></extra>",
        )
    )
    last_actual = history_monthly.iloc[-1]
    fig.add_trace(
        go.Scatter(
            x=[last_actual["label_bulan"], bulan_label(target_period)],
            y=[
                float(last_actual["pendapatan_bersih"]) / 1_000_000,
                float(forecast["predicted_monthly"]) / 1_000_000,
            ],
            mode="lines+markers",
            name="Perkiraan SES",
            line=dict(color="#e58a32", width=3.5, dash="dash"),
            marker=dict(
                size=10,
                color="#e58a32",
                line=dict(color="#ffffff", width=1.5),
            ),
            customdata=[
                float(last_actual["pendapatan_bersih"]),
                float(forecast["predicted_monthly"]),
            ],
            hovertemplate="%{x}<br>Nilai: Rp%{customdata:,.0f}<extra></extra>",
        )
    )
    apply_chart_layout(fig, height=430)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=None, tickangle=-18, showgrid=False)
    fig.update_yaxes(title="Juta Rupiah", showgrid=True, gridcolor="#e9efeb")
    st.subheader("Grafik pendapatan aktual dan perkiraan")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Evaluasi model dari eksperimen notebook"):
        st.caption(
            "Evaluasi model tetap menggunakan skema kronologis penelitian: "
            "validasi April–Juli 2026 dan holdout testing Agustus 2026. "
            "Pengaturan rentang di atas hanya mengubah skenario prediksi."
        )
        try:
            latest_period = monthly["month"].max()
            evaluation = get_experiment_evaluation(
                financial,
                target_month=str(latest_period + 1),
                operating_days=int(operating_days),
            )
            validation = evaluation["validation_summary"].copy()
            validation["MAE bulanan"] = validation["MAE_Bulanan"].map(format_rupiah)
            validation_view = validation[
                ["Model", "MAE bulanan", "MAPE_Bulanan_pct", "WAPE_Bulanan_pct"]
            ].rename(
                columns={
                    "MAPE_Bulanan_pct": "MAPE (%)",
                    "WAPE_Bulanan_pct": "WAPE (%)",
                }
            )
            st.write("**Hasil validasi**")
            st.dataframe(validation_view, use_container_width=True, hide_index=True)

            testing = evaluation["testing_summary"][
                ["Model", "Galat_Bulanan_pct", "Peringkat_Testing"]
            ].rename(
                columns={
                    "Galat_Bulanan_pct": "Galat bulanan (%)",
                    "Peringkat_Testing": "Peringkat",
                }
            )
            st.write("**Holdout testing Agustus 2026**")
            st.dataframe(testing, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(
                "Evaluasi eksperimen belum dapat ditampilkan untuk dataset aktif. "
                f"Detail: {exc}"
            )


# ---------------------------------------------------------------------
# HALAMAN 4 — ANALISIS POS
# ---------------------------------------------------------------------
def _prepare_top_table(
    frame: pd.DataFrame,
    columns: list[str],
    rename: dict[str, str],
    rupiah_columns: list[str] | None = None,
    decimal_columns: list[str] | None = None,
    percent_columns: list[str] | None = None,
) -> pd.DataFrame:
    result = frame.copy()
    selected = [col for col in columns if col in result.columns]
    result = result[selected].copy()
    for col in rupiah_columns or []:
        if col in result.columns:
            result[col] = result[col].map(format_rupiah)
    for col in decimal_columns or []:
        if col in result.columns:
            result[col] = result[col].map(lambda x: format_angka(x, 2))
    for col in percent_columns or []:
        if col in result.columns:
            result[col] = result[col].map(
                lambda x: "—" if pd.isna(x) else f"{float(x):+.2f}%"
            )
    return result.rename(columns=rename)


def show_pos_analysis(dataset: dict):
    st.title("Analisis Penjualan Produk")
    st.caption(
        "Gunakan informasi frekuensi penjualan, nilai penjualan, laba POS, "
        "dan tren Qty untuk membantu memeriksa ketersediaan produk."
    )

    result = get_pos_analysis(dataset["pos"], dataset["financial_all"])
    summary = result["summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baris Penjualan POS", f"{summary.get('baris_pos', 0):,}".replace(",", "."))
    k2.metric(
        "Produk dengan Kode Stock",
        f"{summary.get('kode_stock_valid', 0):,}".replace(",", "."),
    )
    k3.metric(
        "Produk Perlu Verifikasi",
        f"{summary.get('jumlah_produk_master_perlu_verifikasi', 0):,}".replace(",", "."),
        help="Kode Stock yang tercatat memiliki variasi nama barang atau golongan.",
    )
    k4.metric(
        "Qty Negatif (Audit)",
        f"{summary.get('baris_qty_negatif', 0):,}".replace(",", "."),
        help="Ditampilkan untuk pemeriksaan; tidak dihitung sebagai Qty positif.",
    )

    st.info(
        "Daftar produk di bawah menunjukkan apa yang sering terjual atau memiliki "
        "nilai penjualan/laba POS besar. Hasilnya membantu menentukan produk yang "
        "perlu diperiksa ketersediaannya, bukan menghitung jumlah restock."
    )

    tab_priority, tab_frequency, tab_value, tab_profit, tab_trend, tab_audit = st.tabs(
        [
            "Prioritas Stok",
            "Sering Terjual",
            "Nilai Penjualan",
            "Laba POS",
            "Tren per Produk",
            "Audit Data",
        ]
    )


    with tab_priority:
        st.subheader("10 Produk Prioritas Pemeriksaan Stok")
        st.caption(
            "Prioritas berdasarkan Weighted Scoring: "
            "frekuensi penjualan 40%, rata-rata Qty terbaru 30%, "
            "dan perubahan tren Qty 30%."
        )

        prioritas = result["top_10_prioritas"].copy()


            # Grafik 10 produk prioritas pemeriksaan stok
        grafik = prioritas.sort_values(
                "indeks_prioritas",
                ascending=True,
            ).copy()

        fig_prioritas = go.Figure(
                go.Bar(
                    x=grafik["indeks_prioritas"],
                    y=grafik["nama_barang"],
                    orientation="h",
                    marker=dict(color="#287a59"),
                    text=grafik["indeks_prioritas"].map(
                        lambda x: f"{x:.2f}"
                    ),
                    textposition="outside",
                    hovertemplate=(
                        "%{y}<br>"
                        "Indeks Prioritas: %{x:.2f}"
                        "<extra></extra>"
                    ),
                )
            )

        apply_chart_layout(fig_prioritas, height=480)

        fig_prioritas.update_layout(
                showlegend=False,
                margin=dict(l=15, r=65, t=20, b=30),
            )

        fig_prioritas.update_xaxes(
                title="Indeks Prioritas",
                range=[
                    0,
                    max(grafik["indeks_prioritas"]) * 1.15,
                ],
            )

        fig_prioritas.update_yaxes(
                title=None,
                showgrid=False,
            )

        st.plotly_chart(
                fig_prioritas,
                use_container_width=True,
            )

        st.caption(
                "Semakin tinggi indeks prioritas, semakin tinggi "
                "prioritas produk untuk diperiksa persediaannya."
            )

        if not prioritas.empty:
            tampilan = prioritas[
                [
                    "kode_stock",
                    "nama_barang",
                    "hari_terjual_3_bulan_terbaru",
                    "rata_qty_3_bulan_terbaru",
                    "perubahan_qty_pct",
                    "indeks_prioritas",
                    "interpretasi",
                ]
            ].copy()

            tampilan.columns = [
                "Kode Stock",
                "Nama Barang",
                "Hari Terjual (3 Bulan)",
                "Rata-rata Qty Terbaru",
                "Perubahan Qty (%)",
                "Indeks Prioritas",
                "Interpretasi",
            ]
            with st.expander("Lihat rincian 10 produk prioritas"):
                st.dataframe(
                    tampilan,
                    use_container_width=True,
                    hide_index=True,
            )

            st.info(
                "Hasil ini menunjukkan produk yang perlu "
                "diprioritaskan untuk pemeriksaan stok, "
                "bukan prediksi jumlah barang yang harus dibeli."
            )
        else:
            st.warning(
                "Analisis prioritas memerlukan minimal "
                "6 bulan data POS yang sesuai."
            )

    with tab_frequency:
        st.subheader("10 produk yang paling sering tercatat terjual")
        freq = result["produk_frekuensi_tertinggi"].copy()
        if not freq.empty:
            fig = make_pos_bar_chart(
                freq,
                "hari_dengan_qty_positif",
                "Jumlah hari dengan Qty positif",
                "#287a59",
                money=False,
            )
            st.plotly_chart(fig, use_container_width=True)
            freq_view = _prepare_top_table(
                freq,
                ["kode_stock", "nama_barang", "hari_dengan_qty_positif", "total_nilai_pos"],
                {
                    "kode_stock": "Kode Stock",
                    "nama_barang": "Nama Barang",
                    "hari_dengan_qty_positif": "Hari Tercatat Terjual",
                    "total_nilai_pos": "Total Nilai POS",
                },
                rupiah_columns=["total_nilai_pos"],
            )
            with st.expander("Lihat rincian 10 produk"):
                st.dataframe(freq_view, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada ringkasan frekuensi produk.")

    with tab_value:
        st.subheader("10 produk dengan nilai penjualan POS tertinggi")
        value = result["produk_nilai_tertinggi"].copy()
        if not value.empty:
            fig = make_pos_bar_chart(
                value,
                "total_nilai_pos",
                "Nilai Penjualan (Rupiah)",
                "#287a59",
                money=True,
            )
            st.plotly_chart(fig, use_container_width=True)
            value_view = _prepare_top_table(
                value,
                ["kode_stock", "nama_barang", "total_nilai_pos", "total_laba_pos"],
                {
                    "kode_stock": "Kode Stock",
                    "nama_barang": "Nama Barang",
                    "total_nilai_pos": "Total Nilai POS",
                    "total_laba_pos": "Total Laba POS",
                },
                rupiah_columns=["total_nilai_pos", "total_laba_pos"],
            )
            with st.expander("Lihat rincian 10 produk"):
                st.dataframe(value_view, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada ringkasan Nilai POS.")

    with tab_profit:
        st.subheader("10 produk dengan Laba POS tertinggi")
        profit = result["produk_laba_tertinggi"].copy()
        if not profit.empty:
            fig = make_pos_bar_chart(
                profit,
                "total_laba_pos",
                "Laba POS (Rupiah)",
                "#d58a36",
                money=True,
            )
            st.plotly_chart(fig, use_container_width=True)
            profit_view = _prepare_top_table(
                profit,
                ["kode_stock", "nama_barang", "total_laba_pos", "total_nilai_pos"],
                {
                    "kode_stock": "Kode Stock",
                    "nama_barang": "Nama Barang",
                    "total_laba_pos": "Total Laba POS",
                    "total_nilai_pos": "Total Nilai POS",
                },
                rupiah_columns=["total_laba_pos", "total_nilai_pos"],
            )
            with st.expander("Lihat rincian 10 produk"):
                st.dataframe(profit_view, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada ringkasan Laba POS.")

    with tab_trend:
        st.subheader("Perubahan Qty penjualan per produk")
        st.caption(
            "Pilih satu produk untuk melihat riwayat Qty bulanannya. Grafik tidak "
            "membandingkan Qty antarproduk karena satuan setiap produk belum tersedia."
        )
        sku_monthly = result["sku_monthly_qty"]
        top_value = result["produk_nilai_tertinggi"]
        if not sku_monthly.empty and not top_value.empty:
            top_codes = top_value.head(10)["kode_stock"].astype(str).tolist()
            name_map = (
                result["sku_master"]
                .drop_duplicates("kode_stock")
                .set_index("kode_stock")["nama_barang"]
                .to_dict()
            )
            selected_code = st.selectbox(
                "Pilih produk",
                options=top_codes,
                format_func=lambda code: (
                    f"{name_map.get(code, 'Nama tidak tersedia')} — {code}"
                ),
                key="pos_trend_sku",
            )
            series = sku_monthly.loc[selected_code]
            trend = pd.DataFrame(
                {
                    "Bulan": [bulan_label(period) for period in series.index],
                    "Qty tercatat": pd.to_numeric(series.values, errors="coerce"),
                }
            )
            fig = go.Figure(
                go.Scatter(
                    x=trend["Bulan"],
                    y=trend["Qty tercatat"],
                    mode="lines+markers",
                    line=dict(color="#287a59", width=3.5),
                    marker=dict(
                        color="#287a59",
                        size=9,
                        line=dict(color="#ffffff", width=1.5),
                    ),
                    fill="tozeroy",
                    fillcolor="rgba(40,122,89,.10)",
                    hovertemplate="%{x}<br>Qty tercatat: %{y:,.2f}<extra></extra>",
                    name="Qty tercatat",
                )
            )
            apply_chart_layout(fig, height=390)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=None, tickangle=-15, showgrid=False)
            fig.update_yaxes(title="Qty sesuai catatan POS", showgrid=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Belum ada riwayat Qty bulanan yang dapat ditampilkan.")

    with tab_audit:
        st.subheader("Pemeriksaan kualitas data POS")
        st.caption(
            "Bagian ini membantu menemukan data yang perlu dikonfirmasi sebelum "
            "dipakai sebagai dasar keputusan persediaan."
        )
        audit = result["audit"].copy()
        if not audit.empty:
            st.dataframe(audit, use_container_width=True, hide_index=True)

        with st.expander("Contoh baris Qty negatif"):
            st.caption("Qty negatif dipisahkan untuk audit dan tidak dianggap sebagai permintaan positif.")
            st.dataframe(
                result["baris_qty_negatif"].head(15),
                use_container_width=True,
                hide_index=True,
            )
        with st.expander("Contoh baris tanpa Kode Stock"):
            st.caption("Baris tanpa Kode Stock tidak dimasukkan ke ringkasan per produk.")
            st.dataframe(
                result["baris_tanpa_kode"].head(15),
                use_container_width=True,
                hide_index=True,
            )
        st.caption(
            "Kode Stock dengan variasi nama barang perlu diverifikasi. "
            "Sistem tidak menggabungkan nama barang atau kode secara otomatis."
        )

    st.divider()
    st.subheader("Cari produk")
    st.caption("Cari berdasarkan nama barang atau Kode Stock untuk melihat ringkasan produk.")
    all_products = result["ringkasan_sku"].copy()
    if all_products.empty:
        st.info("Belum ada ringkasan produk.")
    else:
        search_col, status_col = st.columns([2, 1])
        with search_col:
            search = st.text_input(
                "Nama barang atau Kode Stock",
                placeholder="Contoh: sekrup, tee dos, atau kode stok",
            )
        with status_col:
            status_options = ["Semua"] + sorted(
                all_products["status_master"].dropna().unique().tolist()
            )
            selected_status = st.selectbox(
            "Status data produk",
            status_options,
            format_func=lambda status: {
                "Master konsisten pada data yang terbaca": "Data barang sesuai",
                "Perlu verifikasi master produk": "Perlu cek data barang",
            }.get(status, status),
            )

        if search:
            mask = (
                all_products["nama_barang"].astype(str).str.contains(
                    search, case=False, na=False
                )
                | all_products["kode_stock"].astype(str).str.contains(
                    search, case=False, na=False
                )
            )
            all_products = all_products.loc[mask]
        if selected_status != "Semua":
            all_products = all_products.loc[
                all_products["status_master"] == selected_status
            ]

        all_products = all_products.sort_values(
            "total_nilai_pos", ascending=False, na_position="last"
        )
        all_view = _prepare_top_table(
            all_products,
            [
                "kode_stock",
                "nama_barang",
                "golongan",
                "hari_dengan_qty_positif",
                "total_nilai_pos",
                "total_laba_pos",
                "status_master",
            ],
            {
                "kode_stock": "Kode Stock",
                "nama_barang": "Nama Barang",
                "golongan": "Golongan",
                "hari_dengan_qty_positif": "Hari Tercatat Terjual",
                "total_nilai_pos": "Total Nilai POS",
                "total_laba_pos": "Total Laba POS",
                "status_master": "Status Data Produk",
            },
            rupiah_columns=["total_nilai_pos", "total_laba_pos"],
        )

        all_view["Status Data Produk"] = all_view["Status Data Produk"].replace({
                    "Master konsisten pada data yang terbaca": "Data barang sesuai",
                    "Perlu verifikasi master produk": "Perlu cek data barang",
                })

        st.dataframe(all_view, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# HALAMAN 5 — UPLOAD DATA
# ---------------------------------------------------------------------
def show_upload_page():
    st.title("Upload Data")
    st.caption(
        "Unggah workbook Excel perusahaan. File yang lolos validasi menjadi sumber "
        "data aktif untuk seluruh halaman aplikasi."
    )

    st.info(
    "Format yang didukung adalah workbook Excel (.xls dan .xlsx) "
    "dengan struktur worksheet keuangan harian dan tabel Analisa POS. "
    "Setiap file disimpan sebagai versi tersendiri. Data bulanannya "
    "akan ditambahkan ke database kumulatif."
    )
    if "upload_widget_version" not in st.session_state:
        st.session_state["upload_widget_version"] = 0
    uploaded_file = st.file_uploader(
        "Pilih workbook Excel",
        type=["xlsx", "xls"],
        help="Data bulanan akan digabungkan secara kumulatif. "
        "Jika periode yang sama diunggah ulang, periode tersebut diperbarui.",
        key=f"workbook_uploader_{st.session_state['upload_widget_version']}",
    )
    if uploaded_file is not None:
        st.write(f"**Nama file:** {uploaded_file.name}")
        st.write(f"**Ukuran file:** {uploaded_file.size / (1024 * 1024):.2f} MB")
        if st.button("Validasi dan simpan dataset", type="primary"):
            try:
                content = uploaded_file.getvalue()

                checked = load_dataset_from_bytes(
                    content,
                    uploaded_file.name,
                )

                if checked["financial"].empty:
                    raise ValueError(
                        "Workbook tidak memiliki observasi Pendapatan Bersih yang valid."
                    )

                if checked["pos"].empty:
                    raise ValueError(
                        "Tabel Analisa POS tidak ditemukan atau tidak memiliki baris produk."
                    )

                # 1. Migrasikan upload lama jika database bulanan masih kosong.
                existing_months = get_monthly_datasets(DB_PATH)

                if not existing_months:
                    previous_upload = get_latest_upload(DB_PATH)

                    if previous_upload is not None:
                        previous_dataset = load_dataset_from_bytes(
                            previous_upload["file_content"],
                            previous_upload["filename"],
                        )

                        migrated_months = save_dataset_months(
                            DB_PATH,
                            previous_dataset,
                            source_upload_id=previous_upload["id"],
                        )

                        if not migrated_months:
                            raise ValueError(
                                "Upload sebelumnya tidak menghasilkan dataset bulanan."
                            )

                # 2. Simpan workbook baru sebagai riwayat upload.
                upload_id = save_uploaded_workbook(
                    DB_PATH,
                    uploaded_file.name,
                    content,
                    checked["summary"],
                )

                # 3. Simpan atau perbarui setiap dataset bulanan.
                try:
                    saved_months = save_dataset_months(
                        DB_PATH,
                        checked,
                        source_upload_id=upload_id,
                    )

                    if not saved_months:
                        raise ValueError(
                            "Tidak ditemukan dataset bulanan yang valid."
                        )

                except Exception:
                    delete_uploaded_workbook(DB_PATH, upload_id)
                    raise

                # 4. Bersihkan cache agar seluruh halaman membaca data terbaru.
                st.cache_data.clear()

                periode_text = ", ".join(saved_months)

                st.success(
                    "Workbook berhasil divalidasi dan disimpan ke SQLite. "
                    f"Jumlah bulan diproses: {len(saved_months)}. "
                    f"Periode: {periode_text}. "
                    f"Observasi Pendapatan Bersih: "
                    f"{checked['summary']['observasi_pendapatan_bersih']}; "
                    f"baris POS: {checked['summary']['baris_pos']:,}. "
                    "Dataset bulanan berhasil diperbarui secara kumulatif."
                )

                st.session_state["upload_widget_version"] += 1
                st.rerun()

            except Exception as exc:
                st.error(f"Dataset tidak dapat diproses: {exc}")

    st.divider()
    st.subheader("Riwayat upload")
    history = list_upload_history(DB_PATH)

    if not history:
        st.info(
            "Belum ada file yang diunggah. Database masih kosong. "
            "Unggah workbook Excel yang valid untuk mulai menggunakan aplikasi."
        )
        return

    # list_upload_history diurutkan dari upload terbaru ke terlama.
    active_upload_id = history[0]["ID"]
    st.caption(
        "Dataset aktif merupakan gabungan data bulanan dari seluruh file "
        "yang masih tersimpan. Jika terdapat periode yang sama, "
        "data dari upload terbaru digunakan."
    )

    pending_delete_id = st.session_state.get("confirm_delete_upload_id")
    pending_record = next(
        (item for item in history if item["ID"] == pending_delete_id),
        None,
    )
    if pending_delete_id is not None and pending_record is None:
        st.session_state.pop("confirm_delete_upload_id", None)
        pending_delete_id = None

    for item in history:
        with st.container(border=True):
            info_col, status_col, action_col = st.columns([5, 1.5, 1.2])
            with info_col:
                st.markdown(f"**{item['Nama File']}**")
                st.caption(
                    f"ID: {item['ID']}  ·  {item['Waktu Upload']}  ·  "
                    f"{item['Ukuran (MB)']:.2f} MB"
                )
            with status_col:
                if item["ID"] == active_upload_id:
                    st.success("Dataset aktif")
                else:
                    st.caption("Tersimpan")
            with action_col:
                if st.button(
                    "Hapus",
                    key=f"delete_upload_{item['ID']}",
                    type="secondary",
                    use_container_width=True,
                ):
                    st.session_state["confirm_delete_upload_id"] = item["ID"]
                    st.rerun()

    if pending_record is not None:
        st.warning(
            f"Hapus permanen **{pending_record['Nama File']}** dari database SQLite? "
            "File dan isi workbook-nya akan dihapus dari daftar penyimpanan aplikasi. "
            "Tindakan ini tidak dapat dibatalkan."
        )
        confirm_col, cancel_col, _ = st.columns([1.4, 1.2, 5])
        with confirm_col:
            if st.button(
                "Ya, hapus permanen",
                key="confirm_delete_upload",
                type="primary",
                use_container_width=True,
            ):
                deleted = delete_upload_and_rebuild(
                    DB_PATH,
                    pending_delete_id,
                    load_dataset_from_bytes,
                )
                st.session_state.pop("confirm_delete_upload_id", None)
                st.cache_data.clear()
                if deleted:
                    st.success("File dan data BLOB berhasil dihapus dari SQLite.")
                else:
                    st.error("File tidak ditemukan. Riwayat mungkin sudah berubah.")
                st.rerun()
        with cancel_col:
            if st.button(
                "Batal",
                key="cancel_delete_upload",
                use_container_width=True,
            ):
                st.session_state.pop("confirm_delete_upload_id", None)
                st.rerun()

    st.caption(
        "Catatan: menghapus satu upload tidak menghapus upload lainnya. "
        "Jika dataset aktif dihapus, upload tersimpan terbaru berikutnya otomatis menjadi aktif. "
        "Jika semua upload dihapus, seluruh menu analisis kembali ke kondisi kosong."
    )

# ---------------------------------------------------------------------
# NAVIGASI UTAMA
# ---------------------------------------------------------------------
def main():
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">W</div>
            <div>
                <div class="brand-name">TB WARNA PRIMA</div>
                <div class="brand-subtitle">Business Intelligence</div>
            </div>
        </div>
        <div class="sidebar-section-label">MENU UTAMA</div>
        """,
        unsafe_allow_html=True,
    )
    menu = st.sidebar.radio(
        "Navigasi",
        [
            "Dashboard",
            "Pendapatan Bulanan",
            "Forecasting",
            "Analisis POS",
            "Upload Data",
        ],
        label_visibility="collapsed",
    )

    dataset, source_name, source_type = get_current_dataset()

    if dataset is None:
        if menu == "Upload Data":
            show_upload_page()
        else:
            # Setiap menu tetap membuka halaman masing-masing meskipun database kosong.
            empty_content = {
                "Dashboard": (
                    "Dashboard Pendapatan",
                    "Sistem informasi analisis pendapatan bersih dan aktivitas penjualan.",
                    "Mulai analisis usaha dengan mengunggah dataset",
                    "Belum ada dataset aktif di aplikasi. Setelah workbook Excel berhasil "
                    "divalidasi dan disimpan, ringkasan pendapatan, forecasting SES, serta "
                    "analisis penjualan produk akan ditampilkan di aplikasi.",
                ),
                "Pendapatan Bulanan": (
                    "Pendapatan Bulanan",
                    "Lihat perkembangan Pendapatan Bersih dan komponen keuangan berdasarkan tahun.",
                    "Data pendapatan belum tersedia",
                    "Unggah workbook Excel yang valid melalui menu Upload Data. Setelah data "
                    "tersimpan, ringkasan dan grafik Pendapatan Bersih per bulan akan muncul di sini.",
                ),
                "Forecasting": (
                    "Perkiraan Pendapatan Bersih",
                    "Simulasi perkiraan pendapatan menggunakan metode Single Exponential Smoothing.",
                    "Forecasting belum dapat dilakukan",
                    "Aplikasi memerlukan data Pendapatan Bersih historis terlebih dahulu. "
                    "Unggah workbook Excel yang valid agar perhitungan SES dapat dijalankan.",
                ),
                "Analisis POS": (
                    "Analisis Penjualan Produk",
                    "Periksa frekuensi penjualan, nilai penjualan, laba POS, dan tren Qty produk.",
                    "Data penjualan produk belum tersedia",
                    "Unggah workbook Excel yang memiliki worksheet keuangan dan tabel Analisa POS. "
                    "Setelah tersimpan, informasi produk dan pemeriksaan kualitas data akan muncul di sini.",
                ),
            }

            page_title, page_caption, hero_title, hero_copy = empty_content[menu]
            st.markdown(
                '<div class="page-kicker">TB WARNA PRIMA · SUKOHARJO</div>',
                unsafe_allow_html=True,
            )
            st.title(page_title)
            st.caption(page_caption)

            st.markdown(
                f"""
                <div class="empty-hero">
                    <div class="empty-kicker">Database belum memiliki dataset aktif</div>
                    <div class="empty-title">{hero_title}</div>
                    <div class="empty-copy">{hero_copy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if menu == "Dashboard":
                st.markdown("#### Langkah memulai")
                step1, step2, step3 = st.columns(3)
                step1.markdown(
                    "**01 · Pilih file**  \nUnggah workbook Excel perusahaan melalui menu Upload Data."
                )
                step2.markdown(
                    "**02 · Validasi**  \nSistem memeriksa worksheet keuangan dan tabel Analisa POS."
                )
                step3.markdown(
                    "**03 · Mulai analisis**  \nFile valid disimpan di SQLite dan menjadi sumber data aplikasi."
                )
            else:
                st.info(
                    "Untuk mulai menggunakan halaman ini, buka menu **Upload Data** "
                    "dan unggah workbook Excel perusahaan."
                )
        st.sidebar.divider()
        st.sidebar.markdown(
            """
            <div class="sidebar-note">
                <strong>Database aplikasi</strong>
                Belum ada dataset aktif. Unggah workbook Excel untuk mulai menggunakan fitur analisis.
            </div>
            """,
            unsafe_allow_html=True,
        )
        tombol_logout()
        return

    if menu == "Dashboard":
        show_dashboard(dataset, source_name, source_type)
    elif menu == "Pendapatan Bulanan":
        show_monthly_financial(dataset)
    elif menu == "Forecasting":
        show_forecasting(dataset["financial"])
    elif menu == "Analisis POS":
        show_pos_analysis(dataset)
    elif menu == "Upload Data":
        show_upload_page()

    st.sidebar.divider()
    st.sidebar.markdown(
        f"""
        <div class="sidebar-note">
            <strong>Dataset aktif</strong>
            {escape(str(source_name))}<br>
            Status: tersimpan di SQLite<br>
            Model utama: SES · α = 0,1
        </div>
        """,
        unsafe_allow_html=True,
    )
    tombol_logout()

if __name__ == "__main__":
    main()
