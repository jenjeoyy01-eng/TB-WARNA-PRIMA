from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook


POLA_SHEET_HARIAN = re.compile(
    r"^(Jan|Feb|Mar|Apr|Mei|Jun|Jul|Agu)_(\d{1,2})-(\d{1,2})-(\d{2})$",
    flags=re.IGNORECASE,
)

KOLOM_POS_WAJIB = {
    "golongan",
    "nama barang",
    "kode stock",
    "qty",
    "nilai",
    "laba",
}


def baca_tanggal_sheet(nama_sheet: str) -> pd.Timestamp | None:
    """Mengambil tanggal dari nama worksheet, misalnya Jan_2-1-26."""
    cocok = POLA_SHEET_HARIAN.match(str(nama_sheet))
    if not cocok:
        return None

    _singkatan_bulan, hari, bulan, tahun = cocok.groups()
    try:
        return pd.Timestamp(
            year=2000 + int(tahun),
            month=int(bulan),
            day=int(hari),
        )
    except ValueError:
        return None


def normalisasi_label(teks: str) -> str:
    """Menormalkan label komponen seperti pada notebook eksperimen."""
    return re.sub(r"[^a-z0-9]+", " ", str(teks).lower()).strip()


def tentukan_jenis_label(teks: str) -> str | None:
    label = normalisasi_label(teks)

    if "pendapatan bersih" in label:
        return "net"
    if "pendapatan bruto" in label or "pendpatan bruto" in label:
        return "gross"
    if "total pengeluaran" in label:
        return "expense"
    if "laba piutang terbayar" in label:
        return "paid_ar"

    # Baris "Piutang" biasa tidak diperlakukan sebagai paid_ar.
    return None


def angka_valid(nilai: Any) -> bool:
    return (
        isinstance(nilai, (int, float, np.integer, np.floating))
        and not isinstance(nilai, (bool, np.bool_))
    )


def ambil_angka_setelah_label(
    baris: tuple[Any, ...],
    posisi_label: int,
) -> tuple[float, list[float]]:
    angka = [
        float(nilai)
        for nilai in baris[posisi_label + 1 :]
        if angka_valid(nilai)
    ]
    if not angka:
        return np.nan, angka
    return angka[0], angka


def ekstrak_keuangan(rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    nilai_komponen = {
        "gross": np.nan,
        "paid_ar": np.nan,
        "expense": np.nan,
        "net": np.nan,
    }
    temuan = {k: [] for k in nilai_komponen}
    ada_konten = False
    masalah: list[str] = []

    for nomor_baris, baris in enumerate(rows, start=1):
        if any(nilai is not None for nilai in baris):
            ada_konten = True

        for posisi, isi in enumerate(baris):
            if not isinstance(isi, str):
                continue

            jenis = tentukan_jenis_label(isi)
            if jenis is None:
                continue

            angka, seluruh_angka = ambil_angka_setelah_label(baris, posisi)
            temuan[jenis].append(
                {
                    "baris_excel": nomor_baris,
                    "label_asli": isi,
                    "nilai": angka,
                    "jumlah_angka": len(seluruh_angka),
                }
            )

    for jenis, daftar_temuan in temuan.items():
        if len(daftar_temuan) > 1:
            masalah.append(f"Label {jenis} ditemukan lebih dari satu kali.")

        if daftar_temuan:
            nilai_komponen[jenis] = daftar_temuan[0]["nilai"]
            if daftar_temuan[0]["jumlah_angka"] > 1:
                masalah.append(
                    f"Baris {jenis} memiliki lebih dari satu angka; perlu pemeriksaan."
                )

    return {
        **nilai_komponen,
        "sheet_has_content": ada_konten,
        "gross_row_found": bool(temuan["gross"]),
        "paid_ar_row_found": bool(temuan["paid_ar"]),
        "expense_row_found": bool(temuan["expense"]),
        "net_row_found": bool(temuan["net"]),
        "extraction_issues": " | ".join(masalah) if masalah else "",
    }


def angka_di_kanan(
    baris: tuple[Any, ...],
    posisi_header: int,
    jarak_maksimal: int = 2,
) -> float:
    """Menangani sel Excel yang mungkin digabung (merged cells)."""
    batas = min(len(baris), posisi_header + jarak_maksimal + 1)
    for posisi in range(posisi_header, batas):
        if angka_valid(baris[posisi]):
            return float(baris[posisi])
    return np.nan


def ekstrak_pos(
    rows: list[tuple[Any, ...]],
    tanggal: pd.Timestamp,
    nama_sheet: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    header_posisi = None
    header_map: dict[str, int] = {}

    for nomor_baris, baris in enumerate(rows, start=1):
        label_baris = [
            str(nilai).strip().lower() if nilai is not None else ""
            for nilai in baris
        ]
        if KOLOM_POS_WAJIB.issubset(set(label_baris)):
            header_posisi = nomor_baris
            header_map = {
                label: label_baris.index(label)
                for label in KOLOM_POS_WAJIB
            }
            break

    if header_posisi is None:
        return [], {
            "sheet": nama_sheet,
            "tanggal": tanggal,
            "header_pos_ditemukan": False,
            "jumlah_baris_produk": 0,
        }

    records: list[dict[str, Any]] = []

    for nomor_baris, baris in enumerate(
        rows[header_posisi:],
        start=header_posisi + 1,
    ):
        # Abaikan baris yang lebih pendek daripada kolom wajib.
        if len(baris) <= max(header_map.values()):
            continue

        nama_barang = baris[header_map["nama barang"]]
        kode_stock = baris[header_map["kode stock"]]
        golongan = baris[header_map["golongan"]]
        qty = baris[header_map["qty"]]

        if (
            not isinstance(nama_barang, str)
            or not nama_barang.strip()
            or not angka_valid(qty)
        ):
            continue

        kode_bersih = (
            str(kode_stock).strip().upper()
            if kode_stock is not None and str(kode_stock).strip()
            else np.nan
        )

        records.append(
            {
                "tanggal": tanggal,
                "bulan": tanggal.to_period("M"),
                "sheet": nama_sheet,
                "baris_excel": nomor_baris,
                "golongan": (
                    str(golongan).strip() if golongan is not None else np.nan
                ),
                "nama_barang": nama_barang.strip(),
                "kode_stock": kode_bersih,
                "qty_raw": float(qty),
                "nilai_pos": angka_di_kanan(
                    baris, header_map["nilai"]
                ),
                "laba_pos": angka_di_kanan(
                    baris, header_map["laba"]
                ),
            }
        )

    return records, {
        "sheet": nama_sheet,
        "tanggal": tanggal,
        "header_pos_ditemukan": True,
        "jumlah_baris_produk": len(records),
    }


def load_dataset(file_path: str | Path) -> dict[str, Any]:
    """
    Membaca workbook dan mengembalikan tabel keuangan serta POS.

    Return:
        {
            "financial_all": seluruh tanggal worksheet harian,
            "financial": tanggal dengan Pendapatan Bersih tercatat,
            "pos": seluruh baris Analisa POS,
            "pos_audit": audit keberadaan tabel POS per worksheet,
            "summary": ringkasan jumlah data
        }
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File Excel tidak ditemukan: {path}")

    workbook = load_workbook(path, data_only=True, read_only=True)

    financial_records: list[dict[str, Any]] = []
    pos_records: list[dict[str, Any]] = []
    pos_audit_records: list[dict[str, Any]] = []

    try:
        for nama_sheet in workbook.sheetnames:
            tanggal = baca_tanggal_sheet(nama_sheet)
            if tanggal is None:
                continue

            ws = workbook[nama_sheet]
            rows = list(ws.iter_rows(values_only=True))

            financial = ekstrak_keuangan(rows)
            financial_records.append(
                {
                    "date": tanggal,
                    "sheet": nama_sheet,
                    **financial,
                }
            )

            records_pos, audit_pos = ekstrak_pos(
                rows=rows,
                tanggal=tanggal,
                nama_sheet=nama_sheet,
            )
            pos_records.extend(records_pos)
            pos_audit_records.append(audit_pos)
    finally:
        workbook.close()

    financial_all = (
        pd.DataFrame(financial_records)
        .sort_values("date")
        .reset_index(drop=True)
    )

    if not financial_all.empty:
        for col in ["gross", "paid_ar", "expense", "net"]:
            financial_all[col] = pd.to_numeric(
                financial_all[col], errors="coerce"
            )

    financial = (
        financial_all.loc[financial_all["net"].notna()]
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )
    if not financial.empty:
        financial["month"] = financial["date"].dt.to_period("M")

    pos = pd.DataFrame(pos_records)
    if not pos.empty:
        for col in ["qty_raw", "nilai_pos", "laba_pos"]:
            pos[col] = pd.to_numeric(pos[col], errors="coerce")
        pos["qty_positif"] = pos["qty_raw"].clip(lower=0)
        pos["qty_negatif"] = pos["qty_raw"].clip(upper=0)
        pos["kode_stock"] = pos["kode_stock"].replace(
            r"^\s*$", np.nan, regex=True
        )

    pos_audit = pd.DataFrame(pos_audit_records)

    summary = {
        "worksheet_harian": len(financial_all),
        "worksheet_kosong": int(
            (~financial_all["sheet_has_content"]).sum()
        ) if not financial_all.empty else 0,
        "worksheet_tanpa_target": int(
            (
                financial_all["sheet_has_content"]
                & financial_all["net"].isna()
            ).sum()
        ) if not financial_all.empty else 0,
        "observasi_pendapatan_bersih": len(financial),
        "worksheet_dengan_header_pos": int(
            pos_audit["header_pos_ditemukan"].sum()
        ) if not pos_audit.empty else 0,
        "baris_pos": len(pos),
        "kode_stock_valid": int(
            pos["kode_stock"].nunique(dropna=True)
        ) if not pos.empty else 0,
        "baris_qty_negatif": int(
            (pos["qty_raw"] < 0).sum()
        ) if not pos.empty else 0,
    }

    return {
        "financial_all": financial_all,
        "financial": financial,
        "pos": pos,
        "pos_audit": pos_audit,
        "summary": summary,
    }
