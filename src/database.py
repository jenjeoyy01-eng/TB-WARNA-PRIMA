from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
import pandas as pd
from io import StringIO

def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection



def init_database(db_path: str | Path) -> None:
    with _connect(db_path) as conn:
        # Tabel penyimpanan file Excel asli.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workbook_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_content BLOB NOT NULL,
                summary_json TEXT
            )
            """
        )

        # Tabel penyimpanan dataset hasil pengolahan per bulan.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monthly_datasets (
                month TEXT PRIMARY KEY,
                source_upload_id INTEGER,
                updated_at TEXT NOT NULL,
                dataset_json TEXT NOT NULL
            )
            """
        )

def save_uploaded_workbook(
    db_path: str | Path,
    filename: str,
    file_content: bytes,
    summary: dict | None = None,
) -> int:
    init_database(db_path)
    uploaded_at = datetime.now().astimezone().isoformat(timespec="seconds")
    summary_json = json.dumps(summary or {}, ensure_ascii=False, default=str)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO workbook_uploads
                (filename, uploaded_at, file_size, file_content, summary_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, uploaded_at, len(file_content), sqlite3.Binary(file_content), summary_json),
        )
        return int(cursor.lastrowid)


def get_latest_upload(db_path: str | Path) -> dict | None:
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, filename, uploaded_at, file_size, file_content, summary_json
            FROM workbook_uploads
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    return dict(row)


def _serialize_dataset(dataset: dict) -> str:
    """Menyimpan DataFrame beserta tipe data setiap kolom."""

    payload = {}

    for nama, nilai in dataset.items():
        if isinstance(nilai, pd.DataFrame):
            frame = nilai.copy()

            # Catat tipe data asli sebelum serialisasi.
            original_dtypes = {
                kolom: str(dtype)
                for kolom, dtype in nilai.dtypes.items()
            }

            # Period harus diubah menjadi teks sementara.
            for kolom in frame.columns:
                if isinstance(frame[kolom].dtype, pd.PeriodDtype):
                    frame[kolom] = frame[kolom].astype(str)

            payload[nama] = {
                "__type__": "dataframe",
                "data": frame.to_json(
                    orient="split",
                    date_format="iso",
                    double_precision=15,
                ),
                "dtypes": original_dtypes,
            }
        else:
            payload[nama] = nilai

    return json.dumps(
        payload,
        ensure_ascii=False,
        default=str,
    )

def _deserialize_dataset(dataset_json: str) -> dict:
    """Mengembalikan DataFrame beserta tipe data aslinya."""

    payload = json.loads(dataset_json)
    dataset = {}

    for nama, nilai in payload.items():
        if (
            isinstance(nilai, dict)
            and nilai.get("__type__") == "dataframe"
        ):
            frame = pd.read_json(
                StringIO(nilai["data"]),
                orient="split",
            )

            # Pulihkan tipe data setiap kolom.
            for kolom, dtype in nilai.get("dtypes", {}).items():
                if kolom not in frame.columns:
                    continue

                if dtype.startswith("period["):
                    freq = dtype[
                        dtype.find("[") + 1:dtype.find("]")
                    ]
                    frame[kolom] = pd.PeriodIndex(
                        frame[kolom].astype(str),
                        freq=freq,
                    )

                elif dtype.startswith("datetime64"):
                    frame[kolom] = pd.to_datetime(
                        frame[kolom],
                        errors="coerce",
                    )

                else:
                    try:
                        frame[kolom] = frame[kolom].astype(dtype)
                    except (TypeError, ValueError):
                        pass

            dataset[nama] = frame
        else:
            dataset[nama] = nilai

    return dataset

def save_monthly_dataset(
    db_path: str | Path,
    month: str,
    dataset: dict,
    source_upload_id: int | None = None,
) -> None:
    """Menyimpan atau memperbarui dataset untuk satu bulan."""

    try:
        datetime.strptime(month, "%Y-%m")
    except ValueError as exc:
        raise ValueError(
            "Format bulan harus YYYY-MM, contoh 2026-09."
        ) from exc

    init_database(db_path)

    dataset_json = _serialize_dataset(dataset)

    updated_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
)

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO monthly_datasets (
                month,
                source_upload_id,
                updated_at,
                dataset_json
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(month) DO UPDATE SET
                source_upload_id = excluded.source_upload_id,
                updated_at = excluded.updated_at,
                dataset_json = excluded.dataset_json
            """,
            (
                month,
                source_upload_id,
                updated_at,
                dataset_json,
            ),
        )


def get_monthly_datasets(db_path: str | Path) -> list[dict]:
    """Mengambil seluruh dataset bulanan berdasarkan urutan waktu."""

    init_database(db_path)

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                month,
                source_upload_id,
                updated_at,
                dataset_json
            FROM monthly_datasets
            ORDER BY month ASC
            """
        ).fetchall()

    return [
        {
            "month": row["month"],
            "source_upload_id": row["source_upload_id"],
            "updated_at": row["updated_at"],
            "dataset": _deserialize_dataset(row["dataset_json"]),
        }
        for row in rows
    ]


def _build_dataset_summary(dataset: dict) -> dict:
    """Membuat ringkasan dengan aturan yang sama seperti data_loader."""

    financial_all = dataset["financial_all"]
    financial = dataset["financial"]
    pos = dataset["pos"]
    pos_audit = dataset["pos_audit"]

    return {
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

def split_dataset_by_month(dataset: dict) -> dict:
    """
    Memisahkan dataset gabungan menjadi dataset per bulan.

    Struktur DataFrame dan aturan ekstraksi dipertahankan.
    """

    date_columns = {
        "financial_all": "date",
        "financial": "date",
        "pos": "tanggal",
        "pos_audit": "tanggal",
    }

    months = set()

    # Mengumpulkan seluruh periode dari setiap komponen.
    for nama, kolom_tanggal in date_columns.items():
        frame = dataset[nama]

        if frame.empty or kolom_tanggal not in frame.columns:
            continue

        tanggal = pd.to_datetime(
            frame[kolom_tanggal],
            errors="coerce",
        )

        periods = tanggal.dt.to_period("M").dropna()
        months.update(periods.tolist())

    hasil = {}

    for period in sorted(months):
        monthly = {}

        for nama, kolom_tanggal in date_columns.items():
            frame = dataset[nama]

            if frame.empty or kolom_tanggal not in frame.columns:
                monthly[nama] = frame.copy()
                continue

            tanggal = pd.to_datetime(
                frame[kolom_tanggal],
                errors="coerce",
            )

            mask = tanggal.dt.to_period("M") == period

            monthly[nama] = (
                frame.loc[mask]
                .copy()
                .reset_index(drop=True)
            )

        monthly["summary"] = _build_dataset_summary(monthly)

        hasil[str(period)] = monthly

    return hasil


def save_dataset_months(
    db_path: str | Path,
    dataset: dict,
    source_upload_id: int | None = None,
) -> list[str]:
    """
    Memisahkan workbook menjadi dataset bulanan
    dan menyimpannya ke SQLite.
    """

    monthly_datasets = split_dataset_by_month(dataset)

    if not monthly_datasets:
        raise ValueError(
            "Tidak ditemukan data bulanan yang valid."
        )

    init_database(db_path)

    updated_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with _connect(db_path) as conn:
        for month, monthly_dataset in monthly_datasets.items():

            dataset_json = _serialize_dataset(monthly_dataset)

            conn.execute(
                """
                INSERT INTO monthly_datasets (
                    month,
                    source_upload_id,
                    updated_at,
                    dataset_json
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(month) DO UPDATE SET
                    source_upload_id = excluded.source_upload_id,
                    updated_at = excluded.updated_at,
                    dataset_json = excluded.dataset_json
                """,
                (
                    month,
                    source_upload_id,
                    updated_at,
                    dataset_json,
                ),
            )

    return list(monthly_datasets.keys())


def combine_monthly_datasets(db_path: str | Path) -> dict:
    """
    Menggabungkan seluruh dataset bulanan dari SQLite
    menjadi satu dataset aktif.
    """

    monthly_records = get_monthly_datasets(db_path)

    if not monthly_records:
        raise ValueError(
            "Belum ada dataset bulanan di database."
        )

    nama_komponen = [
        "financial_all",
        "financial",
        "pos",
        "pos_audit",
    ]

    combined = {}

    for nama in nama_komponen:
        frames = [
            record["dataset"][nama]
            for record in monthly_records
            if nama in record["dataset"]
            and isinstance(record["dataset"][nama], pd.DataFrame)
        ]

        if frames:
            combined[nama] = pd.concat(
                frames,
                ignore_index=True,
            )
        else:
            combined[nama] = pd.DataFrame()

    # Membuat ulang ringkasan dari data hasil penggabungan.
    combined["summary"] = _build_dataset_summary(combined)

    return combined

def list_upload_history(db_path: str | Path) -> list[dict]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, uploaded_at, file_size
            FROM workbook_uploads
            ORDER BY id DESC
            LIMIT 20
            """
        ).fetchall()
    return [
        {
            "ID": row["id"],
            "Nama File": row["filename"],
            "Waktu Upload": row["uploaded_at"],
            "Ukuran (MB)": round(row["file_size"] / (1024 * 1024), 2),
        }
        for row in rows
    ]



def delete_uploaded_workbook(db_path: str | Path, upload_id: int) -> bool:
    """Hapus satu upload beserta BLOB workbook dari SQLite secara permanen."""
    try:
        upload_id = int(upload_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("ID upload harus berupa bilangan bulat.") from exc

    if upload_id <= 0:
        raise ValueError("ID upload tidak valid.")

    init_database(db_path)
    with _connect(db_path) as conn:
        # Minta SQLite menimpa konten halaman yang dihapus, termasuk payload BLOB.
        conn.execute("PRAGMA secure_delete = ON")
        cursor = conn.execute(
            "DELETE FROM workbook_uploads WHERE id = ?",
            (upload_id,),
        )
        return cursor.rowcount > 0


def delete_upload_and_rebuild(
    db_path: str | Path,
    upload_id: int,
    dataset_loader,
) -> bool:
    """
    Hapus workbook dan bangun ulang dataset bulanan
    dari seluruh workbook yang masih tersimpan.
    """
    from contextlib import closing

    init_database(db_path)
    upload_id = int(upload_id)

    if upload_id <= 0:
        raise ValueError("ID upload tidak valid.")

    # 1. Ambil daftar workbook sebelum penghapusan.
    with closing(_connect(db_path)) as conn:
        uploads = conn.execute(
            """
            SELECT id, filename, file_content
            FROM workbook_uploads
            ORDER BY id ASC
            """
        ).fetchall()

    if not any(row["id"] == upload_id for row in uploads):
        return False

    # 2. Siapkan data dari workbook yang tetap disimpan.
    prepared_months = {}

    for row in uploads:
        if row["id"] == upload_id:
            continue

        dataset = dataset_loader(
            row["file_content"],
            row["filename"],
        )

        monthly_data = split_dataset_by_month(dataset)

        for month, month_dataset in monthly_data.items():
            prepared_months[month] = {
                "source_upload_id": row["id"],
                "dataset_json": _serialize_dataset(month_dataset),
            }

        updated_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

    # 3. Hapus workbook dan bangun ulang data secara atomik.
    #    Jika terjadi error, transaksi dibatalkan.
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute("PRAGMA secure_delete = ON")

            conn.execute(
                "DELETE FROM workbook_uploads WHERE id = ?",
                (upload_id,),
            )

            conn.execute("DELETE FROM monthly_datasets")

            for month in sorted(prepared_months):
                record = prepared_months[month]

                conn.execute(
                    """
                    INSERT INTO monthly_datasets (
                        month,
                        source_upload_id,
                        updated_at,
                        dataset_json
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        month,
                        record["source_upload_id"],
                        updated_at,
                        record["dataset_json"],
                    ),
                )

    return True
