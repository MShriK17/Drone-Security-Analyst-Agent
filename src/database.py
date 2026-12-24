"""Lightweight SQLite index for frames and security alerts."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.models import IndexedFrame, SecurityAlert


class SQLiteFrameIndex:
    """SQLite-backed index storing processed drone frames and alerts."""

    def __init__(self, db_path: str | Path = "data/drone_security.db") -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self._is_memory else Path(db_path)
        self._memory_conn: sqlite3.Connection | None = None

        if self._is_memory:
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
        else:
            assert isinstance(self.db_path, Path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            assert self._memory_conn is not None
            try:
                yield self._memory_conn
                self._memory_conn.commit()
            except Exception:
                self._memory_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        """Close the underlying connection when using an in-memory database."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_db(self) -> None:
        """Create the frames and alerts tables and supporting indexes."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    objects_detected TEXT NOT NULL,
                    activity_summary TEXT NOT NULL,
                    raw_description TEXT NOT NULL,
                    altitude_m REAL NOT NULL,
                    battery_pct REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_frames_timestamp
                ON frames (timestamp)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_frames_zone
                ON frames (zone)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_triggered TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommended_action TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
                ON alerts (timestamp)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_alerts_frame_id
                ON alerts (frame_id)
                """
            )

    def insert_frame(self, frame: IndexedFrame) -> None:
        """Insert or replace an indexed frame record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id,
                    timestamp,
                    zone,
                    objects_detected,
                    activity_summary,
                    raw_description,
                    altitude_m,
                    battery_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.timestamp,
                    frame.zone,
                    json.dumps(frame.objects_detected),
                    frame.activity_summary,
                    frame.raw_description,
                    frame.altitude_m,
                    frame.battery_pct,
                ),
            )

    def insert_alert(self, alert: SecurityAlert) -> None:
        """Insert or replace a security alert record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id,
                    frame_id,
                    timestamp,
                    severity,
                    rule_triggered,
                    message,
                    recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.frame_id,
                    alert.timestamp,
                    alert.severity,
                    alert.rule_triggered,
                    alert.message,
                    alert.recommended_action,
                ),
            )

    def query_frames(
        self,
        object_keyword: str | None = None,
        zone: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[IndexedFrame]:
        """Query frames by optional object keyword, zone, and ISO-8601 time window."""
        conditions: list[str] = []
        params: list[str] = []

        if object_keyword is not None and object_keyword.strip():
            pattern = f"%{object_keyword.strip().lower()}%"
            conditions.append(
                "(LOWER(objects_detected) LIKE ? "
                "OR LOWER(activity_summary) LIKE ? "
                "OR LOWER(raw_description) LIKE ?)"
            )
            params.extend([pattern, pattern, pattern])

        if zone is not None and zone.strip():
            conditions.append("LOWER(zone) = LOWER(?)")
            params.append(zone.strip())

        if start_time is not None and start_time.strip():
            conditions.append("timestamp >= ?")
            params.append(start_time.strip())

        if end_time is not None and end_time.strip():
            conditions.append("timestamp <= ?")
            params.append(end_time.strip())

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"""
            SELECT
                frame_id,
                timestamp,
                zone,
                objects_detected,
                activity_summary,
                raw_description,
                altitude_m,
                battery_pct
            FROM frames
            {where_clause}
            ORDER BY timestamp ASC, frame_id ASC
        """

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            IndexedFrame(
                frame_id=row["frame_id"],
                timestamp=row["timestamp"],
                zone=row["zone"],
                objects_detected=json.loads(row["objects_detected"]),
                activity_summary=row["activity_summary"],
                raw_description=row["raw_description"],
                altitude_m=row["altitude_m"],
                battery_pct=row["battery_pct"],
            )
            for row in rows
        ]

    def get_all_alerts(self) -> list[SecurityAlert]:
        """Return all stored alerts ordered chronologically."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    alert_id,
                    frame_id,
                    timestamp,
                    severity,
                    rule_triggered,
                    message,
                    recommended_action
                FROM alerts
                ORDER BY timestamp ASC, alert_id ASC
                """
            ).fetchall()

        return [
            SecurityAlert(
                alert_id=row["alert_id"],
                frame_id=row["frame_id"],
                timestamp=row["timestamp"],
                severity=row["severity"],
                rule_triggered=row["rule_triggered"],
                message=row["message"],
                recommended_action=row["recommended_action"],
            )
            for row in rows
        ]

    def clear_db(self) -> None:
        """Delete all rows from alerts and frames tables."""
        with self._connect() as conn:
            conn.execute("DELETE FROM alerts")
            conn.execute("DELETE FROM frames")
