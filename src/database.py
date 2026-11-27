from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_database(db_path: str | Path) -> None:
    with _connect(db_path) as conn:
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
