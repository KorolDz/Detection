"""SQLite history contains results and file hashes, never media bytes."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import DB_FILE


def save_result(result: dict, database_path: str | Path = DB_FILE) -> int:
    with sqlite3.connect(database_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                file_name TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                mode TEXT NOT NULL,
                verdict TEXT NOT NULL,
                probability REAL,
                raw_score REAL,
                result_json TEXT NOT NULL
            )
        """)
        cursor = conn.execute(
            "INSERT INTO analyses (created_at,file_name,sha256,mode,verdict,probability,raw_score,result_json) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), result["file_name"], result["sha256"],
             result["mode"], result["verdict"], result["probability"], result["raw_score"],
             json.dumps(result, ensure_ascii=False)),
        )
        return int(cursor.lastrowid)


def list_results(database_path: str | Path = DB_FILE, limit: int = 20) -> list[dict]:
    if not Path(database_path).is_file():
        return []
    with sqlite3.connect(database_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id,created_at,file_name,mode,verdict,probability,raw_score FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]

