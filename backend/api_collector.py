"""Generic accumulating API telemetry collector.

Provides a reusable pattern for pulling per-request records from an external
HTTP API that returns a JSON array and accumulating them into a local SQLite
store. This fills the gap between:

  - ``quotas.py`` — polls for *point-in-time* state (utilization %)
  - Session scanners — read *files* written by the agent itself

An ``ApiCollector`` targets APIs that:
  1. Return a JSON array of records on each call.
  2. May be destructive (records consumed on read) OR idempotent (safe to
     re-read), controlled by ``destructive=True/False``.
  3. Have a stable per-record unique key (``record_id_field``) used for
     SQLite deduplication so a restart never double-counts.

The accumulated records are queryable via ``scan_sessions()`` which returns
the same session-dict shape used by ``_scan_sessions_sync()`` in main.py.

Configuration is via environment variables or explicit constructor arguments
so callers can be tested without real network access.

Concrete subclass: ``ClipProxyApiCollector`` for CLIProxyAPI v8's
``GET /v8/management/observability/usage/queue``.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from tt_paths import data_dir

logger = logging.getLogger("tokentelemetry.api_collector")

# ---------------------------------------------------------------------------
# Schema version — bump when the records table shape changes.
# ---------------------------------------------------------------------------
_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Base collector
# ---------------------------------------------------------------------------

@dataclass
class ApiCollectorConfig:
    """Runtime configuration for one ApiCollector.

    All fields can be overridden by environment variables whose names are
    documented per-field.  The concrete subclass sets sensible defaults; a
    caller only needs to supply ``base_url`` and ``api_key``.
    """
    base_url: str                    # e.g. "http://127.0.0.1:8081"
    api_key: str                     # Bearer token / management key
    poll_interval_secs: int = 30     # how often to drain the queue
    batch_size: int = 200            # records per HTTP request
    destructive: bool = True         # True = queue endpoint (pop-on-read)
    record_id_field: str = "request_id"  # unique key for dedup
    db_path: Optional[Path] = None   # defaults to data_dir() / <collector_id>.db
    timeout_secs: int = 10


class ApiCollector(ABC):
    """Base class for accumulating API telemetry collectors.

    Subclasses implement:
      - ``collector_id``: a stable slug used for the SQLite filename and logging.
      - ``display_name``: human-readable label for the UI.
      - ``fetch_url``: the full URL to GET (may include query params).
      - ``parse_records``: validate / normalise raw JSON → list of dicts.
      - ``group_into_sessions``: aggregate records → session dicts.
      - ``has_credentials``: return True when the config looks usable.

    The base class handles:
      - SQLite schema creation and idempotent upserts.
      - Background polling thread lifecycle (start/stop).
      - ``scan_sessions()`` for the session scanner.
    """

    @property
    @abstractmethod
    def collector_id(self) -> str: ...

    @property
    @abstractmethod
    def display_name(self) -> str: ...

    def __init__(self, config: ApiCollectorConfig) -> None:
        self.config = config
        self._db_path = config.db_path or (
            data_dir() / f"api_collector_{self.collector_id}.db"
        )
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._db_ready = False

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def fetch_url(self) -> str:
        """Return the full URL for one poll request."""

    @abstractmethod
    def request_headers(self) -> Dict[str, str]:
        """Return HTTP headers for each poll request."""

    def parse_records(self, raw: Any) -> List[Dict[str, Any]]:
        """Validate and normalise the raw JSON payload → list of records.

        Default: expect a JSON array; return empty list on anything else.
        Subclasses may add field normalisaton or filtering here.
        """
        if not isinstance(raw, list):
            logger.warning("%s: expected array, got %s", self.collector_id, type(raw))
            return []
        result = []
        for item in raw:
            if isinstance(item, dict):
                result.append(item)
        return result

    @abstractmethod
    def group_into_sessions(
        self, records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Aggregate per-request records into session dicts."""

    def has_credentials(self) -> bool:
        """Return True if the config appears usable (URL + key both set)."""
        return bool(self.config.base_url and self.config.api_key)

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _open_db(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS api_records (
                record_id   TEXT PRIMARY KEY,
                collector   TEXT NOT NULL,
                received_at TEXT NOT NULL,
                payload     TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        conn.execute(
            "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
            (str(_SCHEMA_VERSION),),
        )
        conn.commit()
        return conn

    def _save_records(self, records: List[Dict[str, Any]]) -> int:
        """Persist records to SQLite. Returns number of new rows inserted."""
        if not records:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        try:
            conn = self._open_db()
            with conn:
                for rec in records:
                    rid = str(rec.get(self.config.record_id_field, ""))
                    if not rid:
                        # No stable id — use a hash of the payload
                        import hashlib
                        rid = hashlib.sha1(
                            json.dumps(rec, sort_keys=True).encode()
                        ).hexdigest()
                    try:
                        conn.execute(
                            "INSERT OR IGNORE INTO api_records "
                            "(record_id, collector, received_at, payload) "
                            "VALUES (?, ?, ?, ?)",
                            (rid, self.collector_id, now, json.dumps(rec)),
                        )
                        inserted += conn.execute(
                            "SELECT changes()"
                        ).fetchone()[0]
                    except sqlite3.Error:
                        pass
            conn.close()
        except sqlite3.Error as exc:
            logger.warning("%s: db write error: %s", self.collector_id, exc)
        return inserted

    def load_records(self) -> List[Dict[str, Any]]:
        """Read all stored records from SQLite, oldest first."""
        try:
            conn = self._open_db()
            rows = conn.execute(
                "SELECT payload FROM api_records "
                "WHERE collector = ? ORDER BY received_at ASC",
                (self.collector_id,),
            ).fetchall()
            conn.close()
            result = []
            for row in rows:
                try:
                    result.append(json.loads(row[0]))
                except json.JSONDecodeError:
                    pass
            return result
        except sqlite3.Error as exc:
            logger.warning("%s: db read error: %s", self.collector_id, exc)
            return []

    # ------------------------------------------------------------------
    # HTTP polling
    # ------------------------------------------------------------------

    def _fetch_batch(self) -> List[Dict[str, Any]]:
        url = self.fetch_url()
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "TokenTelemetry",
                **self.request_headers(),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_secs) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                return self.parse_records(raw)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                # API not enabled yet — normal during startup
                return []
            logger.warning(
                "%s: HTTP %d from %s", self.collector_id, exc.code, url
            )
            return []
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s: fetch error: %s", self.collector_id, exc)
            return []

    def poll_once(self) -> int:
        """Drain the queue in one go (loop for destructive endpoints).

        Returns the total number of new records persisted.
        """
        total = 0
        while True:
            batch = self._fetch_batch()
            if not batch:
                break
            new = self._save_records(batch)
            total += new
            if not self.config.destructive or len(batch) < self.config.batch_size:
                break
        return total

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background polling thread (idempotent)."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._run,
                name=f"api-collector-{self.collector_id}",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "%s: collector started (poll=%ds, batch=%d)",
                self.collector_id, self.config.poll_interval_secs,
                self.config.batch_size,
            )

    def stop(self) -> None:
        """Signal the background thread to stop (best-effort)."""
        self._running = False

    def _run(self) -> None:
        # Drain any backlog on startup before entering the timed loop
        if self.has_credentials():
            try:
                n = self.poll_once()
                if n:
                    logger.info("%s: startup drain: %d new records", self.collector_id, n)
            except Exception:  # noqa: BLE001
                pass

        deadline = time.monotonic()
        while self._running:
            deadline += self.config.poll_interval_secs
            if self.has_credentials():
                try:
                    n = self.poll_once()
                    if n:
                        logger.info(
                            "%s: polled %d new records", self.collector_id, n
                        )
                except Exception:  # noqa: BLE001
                    pass
            # Interruptible sleep in 1-second chunks
            remaining = deadline - time.monotonic()
            for _ in range(max(0, int(remaining))):
                if not self._running:
                    break
                time.sleep(1)

    # ------------------------------------------------------------------
    # Session scanner entry point
    # ------------------------------------------------------------------

    def scan_sessions(self) -> List[Dict[str, Any]]:
        """Return session dicts from accumulated records.

        Called by _scan_sessions_sync() in main.py. Never raises.
        """
        if not self.has_credentials():
            return []
        try:
            records = self.load_records()
            return self.group_into_sessions(records)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "%s: scan_sessions error: %s", self.collector_id, exc
            )
            return []


# ---------------------------------------------------------------------------
# Collector registry / service
# ---------------------------------------------------------------------------

class ApiCollectorService:
    """Manages a set of ApiCollectors: starts background threads and
    exposes ``scan_sessions()`` for the session scanner.

    Instantiated once at startup in main.py (lazy, like QuotaService).
    """

    def __init__(self, collectors: Iterable[ApiCollector]) -> None:
        self._collectors = list(collectors)
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start all configured collectors (idempotent)."""
        with self._lock:
            if self._started:
                return
            self._started = True
            for c in self._collectors:
                if c.has_credentials():
                    c.start()

    def stop(self) -> None:
        for c in self._collectors:
            c.stop()

    def scan_sessions(self) -> List[Dict[str, Any]]:
        """Return session dicts from all collectors."""
        sessions: List[Dict[str, Any]] = []
        for c in self._collectors:
            sessions.extend(c.scan_sessions())
        return sessions

    @property
    def active_collector_ids(self) -> List[str]:
        return [c.collector_id for c in self._collectors if c.has_credentials()]



# ---------------------------------------------------------------------------
# Default service factory
# ---------------------------------------------------------------------------

def default_api_collector_service() -> "ApiCollectorService":
    """Build the default collector service.

    Returns an empty service by default.  Concrete collector implementations
    register themselves by passing a list of collectors to
    ``ApiCollectorService([...])`` directly.  This factory is the extension
    point for deployments that want a named set of collectors active at
    startup without importing each collector module at the top level.
    """
    return ApiCollectorService([])
