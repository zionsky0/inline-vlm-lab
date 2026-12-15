"""SQLite remote URI TTL cache and immutable JSONL experiment logger."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class RemoteFileRecord(BaseModel):
    provider: str
    rendition_sha256: str
    remote_uri: str
    mime_type: str
    expires_at: float
    created_at: float


class ExperimentRow(BaseModel):
    run_id: str
    sample_id: str | None = None
    timestamp: float = Field(default_factory=time.time)
    ir_hash: str
    compile_config: dict[str, Any]
    compile_config_hash: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    candidates_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    ttft_ms: float | None = None
    total_latency_ms: float | None = None
    raw_output: str
    expected_answer: str | None = None
    exact_match: bool | None = None
    permutation_map: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LabStore:
    """Manages SQLite TTL cache for uploaded provider files and experiment logs."""

    def __init__(self, db_path: Path | str = "data/lab.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS remote_files (
                    provider TEXT NOT NULL,
                    rendition_sha256 TEXT NOT NULL,
                    remote_uri TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (provider, rendition_sha256)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    sample_id TEXT,
                    timestamp REAL NOT NULL,
                    ir_hash TEXT NOT NULL,
                    compile_config_hash TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER,
                    candidates_tokens INTEGER,
                    cached_tokens INTEGER,
                    total_tokens INTEGER,
                    ttft_ms REAL,
                    total_latency_ms REAL,
                    exact_match INTEGER,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_valid_remote_file(
        self,
        provider: str,
        rendition_sha256: str,
        *,
        safety_margin_seconds: float = 300.0,
    ) -> RemoteFileRecord | None:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT provider, rendition_sha256, remote_uri, mime_type, expires_at, created_at
                FROM remote_files
                WHERE provider = ? AND rendition_sha256 = ?
                """,
                (provider, rendition_sha256),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] - safety_margin_seconds <= now:
            return None
        return RemoteFileRecord(**dict(row))

    def put_remote_file(self, record: RemoteFileRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO remote_files (provider, rendition_sha256, remote_uri, mime_type, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, rendition_sha256) DO UPDATE SET
                    remote_uri = excluded.remote_uri,
                    mime_type = excluded.mime_type,
                    expires_at = excluded.expires_at,
                    created_at = excluded.created_at
                """,
                (
                    record.provider,
                    record.rendition_sha256,
                    record.remote_uri,
                    record.mime_type,
                    record.expires_at,
                    record.created_at,
                ),
            )
            conn.commit()

    def log_experiment(self, row: ExperimentRow, *, jsonl_path: Path | str | None = None) -> None:
        payload_json = row.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, sample_id, timestamp, ir_hash, compile_config_hash,
                    provider, model, prompt_tokens, candidates_tokens, cached_tokens,
                    total_tokens, ttft_ms, total_latency_ms, exact_match, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.run_id,
                    row.sample_id,
                    row.timestamp,
                    row.ir_hash,
                    row.compile_config_hash,
                    row.provider,
                    row.model,
                    row.prompt_tokens,
                    row.candidates_tokens,
                    row.cached_tokens,
                    row.total_tokens,
                    row.ttft_ms,
                    row.total_latency_ms,
                    None if row.exact_match is None else int(row.exact_match),
                    payload_json,
                ),
            )
            conn.commit()

        if jsonl_path is not None:
            p = Path(jsonl_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(payload_json + "\n")

    def list_recent_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]
