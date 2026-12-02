"""SQLite persistence for CivicLens operational complaints, parent incidents, and reviewer feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CivicLensDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT,
                    category TEXT,
                    location TEXT,
                    status TEXT DEFAULT 'Open',
                    linked_count INTEGER DEFAULT 1,
                    created_at TEXT,
                    updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS complaints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    complaint_id TEXT UNIQUE,
                    incident_id TEXT,
                    source_type TEXT DEFAULT 'Individual complaint submission',
                    text TEXT NOT NULL,
                    location TEXT,
                    timestamp TEXT,
                    detected_language TEXT,
                    predicted_category TEXT,
                    predicted_urgency TEXT,
                    calibrated_confidence REAL,
                    requires_human_review INTEGER DEFAULT 0,
                    review_status TEXT DEFAULT 'pending',
                    reviewed_category TEXT,
                    reviewed_urgency TEXT,
                    reviewer_notes TEXT,
                    analysis_json TEXT,
                    created_at TEXT
                )
                """
            )
            # Lightweight schema migration for existing DB files
            cols = {r[1] for r in conn.execute("PRAGMA table_info(complaints)").fetchall()}
            if "incident_id" not in cols:
                conn.execute("ALTER TABLE complaints ADD COLUMN incident_id TEXT")
            if "source_type" not in cols:
                conn.execute("ALTER TABLE complaints ADD COLUMN source_type TEXT DEFAULT 'Individual complaint submission'")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS duplicate_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    complaint_id_1 TEXT NOT NULL,
                    complaint_id_2 TEXT NOT NULL,
                    similarity_score REAL,
                    decision TEXT NOT NULL,
                    notes TEXT,
                    created_at TEXT
                )
                """
            )

    def create_incident(self, title: str, category: str, location: str | None) -> str:
        self._init_tables()
        inc_id = f"INC_{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO incidents (incident_id, title, category, location, status, linked_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'Open', 1, ?, ?)
                """,
                (inc_id, title[:140], category, location, now, now),
            )
        return inc_id

    def save_analysis(
        self,
        complaint_id: str,
        payload: dict[str, Any],
        source_type: str = "Individual complaint submission",
    ) -> str:
        self._init_tables()
        now = datetime.now(timezone.utc).isoformat()
        ts = payload.get("timestamp") or now
        inc_id = payload.get("incident_id") or self.create_incident(
            payload["text"],
            payload.get("predicted_category") or "Other",
            payload.get("extracted_location"),
        )
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO complaints (
                    complaint_id, incident_id, source_type, text, location, timestamp, detected_language,
                    predicted_category, predicted_urgency, calibrated_confidence,
                    requires_human_review, analysis_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    complaint_id,
                    inc_id,
                    source_type,
                    payload["text"],
                    payload.get("extracted_location"),
                    ts,
                    payload.get("detected_language"),
                    payload.get("predicted_category"),
                    payload.get("predicted_urgency"),
                    payload.get("calibrated_confidence"),
                    1 if payload.get("requires_human_review") else 0,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
        return inc_id

    def get_operational_complaints(self, limit: int = 5000) -> list[dict[str, Any]]:
        """Return registered operational complaints joined with their parent incident status."""
        self._init_tables()
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COALESCE(i.status, 'Open') AS incident_status
                FROM complaints c
                LEFT JOIN incidents i ON c.incident_id = i.incident_id
                ORDER BY c.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_operational_filtered(
        self,
        date_range: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        location: str | None = None,
        department: str | None = None,
        language: str | None = None,
        urgency: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query operational SQLite complaints with optional filters (never touches historical datasets)."""
        rows = self.get_operational_complaints(limit=5000)
        if not rows:
            return []

        from datetime import timedelta
        now = datetime.now(timezone.utc)
        cutoff = None
        if date_range == "today":
            cutoff = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif date_range == "7d":
            cutoff = now - timedelta(days=7)
        elif date_range == "30d":
            cutoff = now - timedelta(days=30)

        filtered = []
        for r in rows:
            cat = r.get("reviewed_category") or r.get("predicted_category") or "Other"
            urg = r.get("reviewed_urgency") or r.get("predicted_urgency") or "Low"
            lang = r.get("detected_language") or "en"
            loc = (r.get("location") or "").strip()

            if department and department != "all" and cat.lower() != department.lower():
                continue
            if urgency and urgency != "all" and urg.lower() != urgency.lower():
                continue
            if language and language != "all" and lang.lower() != language.lower():
                continue
            if location and location != "all" and location.lower() not in loc.lower():
                continue

            ts_str = r.get("timestamp") or r.get("created_at")
            if ts_str and (cutoff is not None or (date_range == "custom" and (start_date or end_date))):
                try:
                    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if cutoff is not None and dt < cutoff:
                        continue
                    if date_range == "custom":
                        if start_date:
                            sd = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
                            if dt < sd:
                                continue
                        if end_date:
                            ed = datetime.fromisoformat(end_date).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
                            if dt > ed:
                                continue
                except Exception:
                    pass

            r["effective_category"] = cat
            r["effective_urgency"] = urg
            filtered.append(r)
        return filtered

    def get_operational_stats(self) -> dict[str, int]:
        self._init_tables()
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            searchable = conn.execute(
                """
                SELECT COUNT(*) FROM complaints c
                LEFT JOIN incidents i ON c.incident_id = i.incident_id
                WHERE COALESCE(i.status, 'Open') != 'Resolved'
                """
            ).fetchone()[0]
            unique_inc = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            linked = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN linked_count > 1 THEN linked_count - 1 ELSE 0 END), 0) FROM incidents"
            ).fetchone()[0]
            return {
                "total_registered_complaints": int(total),
                "searchable_operational_complaints": int(searchable),
                "unique_incident_count": int(unique_inc),
                "linked_complaint_count": int(linked),
            }

    def update_incident_status(self, incident_id: str, status: str) -> bool:
        if status not in ("Open", "In Progress", "Resolved"):
            return False
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE incidents SET status = ?, updated_at = ? WHERE incident_id = ?",
                (status, now, incident_id),
            )
            return cur.rowcount > 0

    def link_duplicate_to_parent(self, child_complaint_id: str, target_complaint_id: str) -> str | None:
        """Link child_complaint_id to target_complaint_id's parent incident while preserving both complaints."""
        self._init_tables()
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            t_row = conn.execute(
                """
                SELECT c.incident_id, COALESCE(i.status, 'Open') AS status
                FROM complaints c
                LEFT JOIN incidents i ON c.incident_id = i.incident_id
                WHERE c.complaint_id = ?
                """,
                (target_complaint_id,),
            ).fetchone()
            c_row = conn.execute(
                "SELECT incident_id FROM complaints WHERE complaint_id = ?",
                (child_complaint_id,),
            ).fetchone()
            if not t_row or not t_row["incident_id"]:
                return None
            if t_row["status"] == "Resolved":
                # Resolved incidents must not absorb new recurrences
                return None
            parent_inc_id = t_row["incident_id"]
            if c_row and c_row["incident_id"] == parent_inc_id:
                return parent_inc_id

            old_inc_id = c_row["incident_id"] if c_row else None
            if c_row:
                conn.execute(
                    "UPDATE complaints SET incident_id = ? WHERE complaint_id = ?",
                    (parent_inc_id, child_complaint_id),
                )
            cnt = conn.execute(
                "SELECT COUNT(*) FROM complaints WHERE incident_id = ?",
                (parent_inc_id,),
            ).fetchone()[0]
            conn.execute(
                "UPDATE incidents SET linked_count = ?, updated_at = ? WHERE incident_id = ?",
                (cnt, now, parent_inc_id),
            )
            if old_inc_id and old_inc_id != parent_inc_id:
                rem = conn.execute("SELECT COUNT(*) FROM complaints WHERE incident_id = ?", (old_inc_id,)).fetchone()[0]
                if rem == 0:
                    conn.execute("DELETE FROM incidents WHERE incident_id = ?", (old_inc_id,))
            return parent_inc_id

    def list_review_queue(self, only_pending: bool = True, limit: int = 100) -> list[dict[str, Any]]:
        self._init_tables()
        query = "SELECT * FROM complaints"
        if only_pending:
            query += " WHERE requires_human_review = 1 OR review_status = 'pending'"
        query += " ORDER BY id DESC LIMIT ?"
        with self._conn() as conn:
            rows = conn.execute(query, (limit,)).fetchall()
            return [dict(r) for r in rows]

    def submit_feedback(
        self,
        complaint_id: str,
        reviewed_category: str | None = None,
        reviewed_urgency: str | None = None,
        review_status: str = "reviewed",
        notes: str | None = None,
    ) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE complaints
                SET reviewed_category = COALESCE(?, reviewed_category),
                    reviewed_urgency = COALESCE(?, reviewed_urgency),
                    review_status = ?,
                    reviewer_notes = COALESCE(?, reviewer_notes)
                WHERE complaint_id = ?
                """,
                (reviewed_category, reviewed_urgency, review_status, notes, complaint_id),
            )
            return cur.rowcount > 0

    def save_duplicate_decision(
        self,
        complaint_id_1: str,
        complaint_id_2: str,
        similarity_score: float,
        decision: str,
        notes: str | None = None,
    ) -> str | None:
        self._init_tables()
        now = datetime.now(timezone.utc).isoformat()
        linked_inc = None
        if decision == "confirmed":
            linked_inc = self.link_duplicate_to_parent(complaint_id_1, complaint_id_2)
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO duplicate_feedback (complaint_id_1, complaint_id_2, similarity_score, decision, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (complaint_id_1, complaint_id_2, similarity_score, decision, notes, now),
            )
        return linked_inc

    def get_recent_complaints(self, limit: int = 500) -> list[dict[str, Any]]:
        self._init_tables()
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM complaints ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
