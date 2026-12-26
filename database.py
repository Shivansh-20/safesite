"""
SafeSite AI — Lightweight SQLite Persistence Layer
Stores daily worker PPE scan counts, manual override flags, and audit logs
in a local SQLite database so compliance history survives server restarts.
"""

from contextlib import closing
import os
import sqlite3
import time
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "safesite.db")


class SafetyDatabase:
    """Manages local SQLite storage for SafeSite AI daily scan logs."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_date TEXT NOT NULL,
                    scan_time TEXT NOT NULL,
                    worker TEXT NOT NULL,
                    status TEXT NOT NULL,
                    spare_issued INTEGER NOT NULL DEFAULT 0,
                    is_override INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL
                )
                """
            )
            # Backwards-compatible migration for existing databases
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(scan_logs)").fetchall()}
            if "is_override" not in cols:
                conn.execute("ALTER TABLE scan_logs ADD COLUMN is_override INTEGER NOT NULL DEFAULT 0")
            conn.commit()

    def log_scan(
        self,
        worker: str,
        status: str,
        spare_issued: int,
        message: str,
        is_override: bool = False,
        scan_date: Optional[str] = None,
        scan_time: Optional[str] = None,
    ) -> None:
        """Persists a single finalized worker scan to SQLite."""
        date_str = scan_date or time.strftime("%Y-%m-%d")
        time_str = scan_time or time.strftime("%H:%M:%S")
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO scan_logs (scan_date, scan_time, worker, status, spare_issued, is_override, message)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (date_str, time_str, worker, status, int(spare_issued), int(bool(is_override)), message),
            )
            conn.commit()

    def get_today_stats(self, scan_date: Optional[str] = None) -> Dict:
        """Loads today's aggregate counts and recent logs from SQLite."""
        date_str = scan_date or time.strftime("%Y-%m-%d")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT scan_time, worker, status, spare_issued, is_override, message
                FROM scan_logs
                WHERE scan_date = ?
                ORDER BY id ASC
                """,
                (date_str,),
            ).fetchall()

        total_scans = len(rows)
        cleared_count = sum(1 for r in rows if r["status"] == "CLEARED")
        violations_count = total_scans - cleared_count
        spare_ppe_issued = sum(int(r["spare_issued"]) for r in rows)
        overrides_count = sum(int(r["is_override"]) for r in rows)
        logs: List[Dict] = [
            {
                "time": r["scan_time"],
                "worker": r["worker"],
                "status": r["status"],
                "is_override": bool(r["is_override"]),
                "message": r["message"],
            }
            for r in rows[-50:]
        ]

        return {
            "total_scans": total_scans,
            "cleared_count": cleared_count,
            "violations_count": violations_count,
            "spare_ppe_issued": spare_ppe_issued,
            "overrides_count": overrides_count,
            "danger_zone_breaches": 0,
            "logs": logs,
        }

    def clear_today_stats(self, scan_date: Optional[str] = None) -> None:
        """Deletes today's scan logs from SQLite for a fresh shift or site change."""
        date_str = scan_date or time.strftime("%Y-%m-%d")
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM scan_logs WHERE scan_date = ?", (date_str,))
            conn.commit()
