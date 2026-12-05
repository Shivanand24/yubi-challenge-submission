"""SQLite WAL storage backend with DB-level idempotency and SHA-256 hash-chained ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.models import AuditStatus, AuditVerdict, CallTranscript, Turn


class SQLiteAuditStore:
    """Thread-safe SQLite WAL store supporting persist-before-enqueue and tamper-evident audit logs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS calls_wal (
                    call_id TEXT PRIMARY KEY,
                    call_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    error TEXT DEFAULT '',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS call_turns (
                    call_id TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    timestamp TEXT,
                    PRIMARY KEY (call_id, turn_idx)
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    rule_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    turn_span TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    UNIQUE(call_id, rule_id, turn_span)
                );

                CREATE TABLE IF NOT EXISTS audit_chain (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL UNIQUE,
                    call_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_calls_wal_status ON calls_wal(status);
                CREATE INDEX IF NOT EXISTS idx_violations_rule ON violations(rule_id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def persist_pending(self, call: CallTranscript) -> None:
        """Persist raw call payload as PENDING before queuing (crash-completeness guarantee)."""
        now = time.time()
        payload = call.model_dump_json()
        chash = call.content_hash()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO calls_wal (call_id, call_hash, status, payload_json, error, updated_at)
                VALUES (?, ?, 'PENDING', ?, '', ?)
                ON CONFLICT(call_id) DO UPDATE SET
                    call_hash = excluded.call_hash,
                    payload_json = excluded.payload_json,
                    status = CASE
                        WHEN calls_wal.status = 'AUDITED' AND calls_wal.call_hash = excluded.call_hash
                        THEN 'AUDITED'
                        ELSE 'PENDING'
                    END,
                    updated_at = excluded.updated_at
                """,
                (call.call_id, chash, payload, now),
            )
            self._conn.commit()

    def append_turn(self, call_id: str, turn: Turn, seq_idx: int) -> CallTranscript:
        """Persist an incremental turn in sequence-indexed storage and return assembled transcript."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO call_turns (call_id, turn_idx, speaker, text, timestamp)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(call_id, turn_idx) DO UPDATE SET
                    speaker = excluded.speaker,
                    text = excluded.text,
                    timestamp = excluded.timestamp
                """,
                (call_id, seq_idx, turn.speaker, turn.text, turn.timestamp),
            )
            rows = self._conn.execute(
                """
                SELECT turn_idx, speaker, text, timestamp
                FROM call_turns
                WHERE call_id = ?
                ORDER BY turn_idx ASC
                """,
                (call_id,),
            ).fetchall()
            self._conn.commit()

        turns = [
            Turn(
                turn_idx=int(r["turn_idx"]),
                speaker=r["speaker"],
                text=r["text"],
                timestamp=r["timestamp"],
            )
            for r in rows
        ]
        return CallTranscript(call_id=call_id, turns=turns)

    def fetch_pending_calls(self) -> list[CallTranscript]:
        """Recover all calls still in PENDING state after a crash or restart."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM calls_wal WHERE status = 'PENDING' ORDER BY updated_at ASC"
            ).fetchall()
        return [CallTranscript.model_validate_json(r["payload_json"]) for r in rows]

    def mark_dead_letter(self, call_id: str, error: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO calls_wal (call_id, call_hash, status, payload_json, error, updated_at)
                VALUES (?, '', 'DEAD_LETTER', '{}', ?, ?)
                ON CONFLICT(call_id) DO UPDATE SET
                    status = 'DEAD_LETTER',
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (call_id, error[:500], now),
            )
            self._conn.commit()

    @staticmethod
    def _compute_record_hash(
        prev_hash: str,
        call_id: str,
        call_hash: str,
        policy_version: str,
        status: str,
        verdict_canonical: str,
    ) -> str:
        material = f"{prev_hash}|{call_id}|{call_hash}|{policy_version}|{status}|{verdict_canonical}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def save_verdict(self, verdict: AuditVerdict) -> AuditVerdict:
        """Idempotently persist violations and append to the SHA-256 hash-chained audit ledger."""
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT call_hash, policy_version, verdict_json, record_hash FROM audit_chain WHERE call_id = ?",
                (verdict.call_id,),
            ).fetchone()

            if (
                existing is not None
                and existing["call_hash"] == verdict.call_hash
                and existing["policy_version"] == verdict.policy_version
            ):
                restored = AuditVerdict.model_validate_json(existing["verdict_json"])
                restored.record_hash = existing["record_hash"]
                return restored

            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                for v in verdict.violations:
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO violations
                            (call_id, rule_id, rule_name, tier, severity, confidence, turn_span, evidence, rationale)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            verdict.call_id,
                            v.rule_id,
                            v.rule_name,
                            v.tier,
                            v.severity.value,
                            v.confidence,
                            v.turn_span,
                            v.evidence,
                            v.rationale,
                        ),
                    )

                last_row = cur.execute(
                    "SELECT record_hash FROM audit_chain ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = last_row["record_hash"] if last_row is not None else "GENESIS"

                verdict_body = verdict.model_dump(exclude={"record_hash"})
                canonical = json.dumps(verdict_body, sort_keys=True, ensure_ascii=True)
                rec_hash = self._compute_record_hash(
                    prev_hash,
                    verdict.call_id,
                    verdict.call_hash,
                    verdict.policy_version,
                    verdict.status.value,
                    canonical,
                )
                saved = verdict.model_copy(update={"record_hash": rec_hash})
                saved_json = saved.model_dump_json()

                cur.execute(
                    """
                    INSERT INTO audit_chain
                        (call_id, call_hash, policy_version, status, verdict_json, prev_hash, record_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(call_id) DO UPDATE SET
                        call_hash = excluded.call_hash,
                        policy_version = excluded.policy_version,
                        status = excluded.status,
                        verdict_json = excluded.verdict_json,
                        prev_hash = excluded.prev_hash,
                        record_hash = excluded.record_hash
                    """,
                    (
                        saved.call_id,
                        saved.call_hash,
                        saved.policy_version,
                        saved.status.value,
                        saved_json,
                        prev_hash,
                        rec_hash,
                    ),
                )

                cur.execute(
                    "UPDATE calls_wal SET status = 'AUDITED', updated_at = ? WHERE call_id = ?",
                    (now, saved.call_id),
                )
                self._conn.commit()
                return saved
            except Exception:
                self._conn.rollback()
                raise

    def get_verdict(self, call_id: str) -> AuditVerdict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict_json FROM audit_chain WHERE call_id = ?", (call_id,)
            ).fetchone()
        return AuditVerdict.model_validate_json(row["verdict_json"]) if row else None

    def verify_chain(self) -> tuple[bool, int]:
        """Verify integrity of the entire SHA-256 audit hash chain. Returns (valid, length)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT call_id, call_hash, policy_version, status, verdict_json, prev_hash, record_hash "
                "FROM audit_chain ORDER BY seq ASC"
            ).fetchall()

        expected_prev = "GENESIS"
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return False, len(rows)
            verdict = AuditVerdict.model_validate_json(row["verdict_json"])
            canonical = json.dumps(verdict.model_dump(exclude={"record_hash"}), sort_keys=True, ensure_ascii=True)
            recomputed = self._compute_record_hash(
                row["prev_hash"],
                row["call_id"],
                row["call_hash"],
                row["policy_version"],
                row["status"],
                canonical,
            )
            if recomputed != row["record_hash"]:
                return False, len(rows)
            expected_prev = row["record_hash"]
        return True, len(rows)

    def get_summary(self) -> dict[str, Any]:
        """Aggregate audited counts, per-rule violations, and WAL status breakdown."""
        with self._lock:
            wal_counts = {
                r["status"]: r["cnt"]
                for r in self._conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM calls_wal GROUP BY status"
                ).fetchall()
            }
            verdict_counts = {
                r["status"]: r["cnt"]
                for r in self._conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM audit_chain GROUP BY status"
                ).fetchall()
            }
            by_rule = [
                {"rule_id": r["rule_id"], "severity": r["severity"], "count": r["cnt"]}
                for r in self._conn.execute(
                    "SELECT rule_id, severity, COUNT(*) AS cnt FROM violations GROUP BY rule_id, severity ORDER BY cnt DESC"
                ).fetchall()
            ]
            recent = [
                AuditVerdict.model_validate_json(r["verdict_json"]).model_dump()
                for r in self._conn.execute(
                    "SELECT verdict_json FROM audit_chain ORDER BY seq DESC LIMIT 20"
                ).fetchall()
            ]
        chain_ok, chain_len = self.verify_chain()
        return {
            "wal_counts": wal_counts,
            "verdict_counts": verdict_counts,
            "violations_by_rule": by_rule,
            "chain_valid": chain_ok,
            "chain_length": chain_len,
            "recent_verdicts": recent,
        }
