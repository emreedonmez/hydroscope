import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .schema import ARTIFACTS

DB_PATH = ARTIFACTS / "history.sqlite3"


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def save_record(cycle: int, model: str, result: dict, path: Path = DB_PATH) -> dict:
    record = {
        "id": str(uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "model": model,
        "cycle": cycle,
        "result": result,
    }
    with closing(connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS diagnoses (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, cycle INTEGER NOT NULL,
                model TEXT NOT NULL, result TEXT NOT NULL
            )
        """)
        db.execute(
            "INSERT INTO diagnoses VALUES (?, ?, ?, ?, ?)",
            (record["id"], record["created_at"], cycle, model, json.dumps(result, allow_nan=False)),
        )
    return record


def history(limit: int, path: Path = DB_PATH) -> list[dict]:
    if not path.is_file():
        return []
    with closing(connect(path)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'diagnoses'").fetchone() is None:
            return []
        rows = db.execute(
            "SELECT id, created_at, cycle, model, result FROM diagnoses ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [
            {**dict(row), "cost": json.loads(row["result"])["cost"], "result": None} for row in rows
        ]


def get_record(identifier: str, path: Path = DB_PATH) -> dict | None:
    if not path.is_file():
        return None
    with closing(connect(path)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'diagnoses'").fetchone() is None:
            return None
        row = db.execute("SELECT * FROM diagnoses WHERE id = ?", (identifier,)).fetchone()
    return {**dict(row), "result": json.loads(row["result"])} if row else None
