from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/journal.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "date", "side", "entry", "exit", "lots",
    "planned_sl_oz", "pnl_usd", "r_multiple", "note",
]


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            side TEXT NOT NULL,
            entry REAL NOT NULL,
            exit REAL NOT NULL,
            lots REAL NOT NULL,
            planned_sl_oz REAL NOT NULL,
            pnl_usd REAL NOT NULL,
            r_multiple REAL NOT NULL,
            note TEXT
        )
        """
    )
    conn.commit()
    return conn


def insert_trade(row: dict) -> None:
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO trades (date, side, entry, exit, lots, planned_sl_oz, pnl_usd, r_multiple, note)
            VALUES (:date, :side, :entry, :exit, :lots, :planned_sl_oz, :pnl_usd, :r_multiple, :note)
            """,
            row,
        )
        conn.commit()


def load_trades_with_id() -> pd.DataFrame:
    with _conn() as conn:
        return pd.read_sql_query(f"SELECT id, {', '.join(COLUMNS)} FROM trades ORDER BY id DESC", conn)


def delete_trade(trade_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM trades WHERE id = ?", (int(trade_id),))
        conn.commit()


def import_csv_trades(df: pd.DataFrame) -> int:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    clean = df[COLUMNS].copy()
    with _conn() as conn:
        clean.to_sql("trades", conn, if_exists="append", index=False)
        conn.commit()
    return len(clean)
