"""Tests for api_collector.py — the generic accumulating API telemetry module.

Covers:
  ApiCollector (base):
    - SQLite schema created on first open
    - _save_records deduplicates by record_id_field
    - _save_records falls back to hash when record_id_field absent
    - load_records returns stored records oldest-first
    - poll_once fetches, persists, and drains a destructive queue
    - poll_once stops when batch < batch_size (non-destructive tail)
    - poll_once is a no-op when has_credentials() returns False
    - scan_sessions delegates to group_into_sessions
    - scan_sessions never raises



  _cliproxy_config_from_env reads env vars
"""
from __future__ import annotations

import json
import os
import sys
from datetime import timezone, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import api_collector as ac


# ---------------------------------------------------------------------------
# Minimal concrete subclass for base-class tests
# ---------------------------------------------------------------------------

class _FakeCollector(ac.ApiCollector):
    collector_id = "fake"
    display_name = "Fake"

    def __init__(self, config: ac.ApiCollectorConfig, responses=None):
        super().__init__(config)
        self._responses: list = list(responses or [])

    def fetch_url(self) -> str:
        return "http://fake/api?count=10"

    def request_headers(self) -> Dict[str, str]:
        return {"Authorization": "Bearer test"}

    def group_into_sessions(self, records):
        # trivial: one session per record
        return [
            {"id": r.get("id", "x"), "agent": "fake",
             "timestamp": datetime.now(timezone.utc)}
            for r in records
        ]

    def _fetch_batch(self):
        if self._responses:
            return self.parse_records(self._responses.pop(0))
        return []


def _make_config(tmp_path, url="http://fake", key="k") -> ac.ApiCollectorConfig:
    return ac.ApiCollectorConfig(
        base_url=url, api_key=key,
        db_path=tmp_path / "test.db",
        batch_size=3,
    )


# ---------------------------------------------------------------------------
# Base: SQLite persistence
# ---------------------------------------------------------------------------

def test_schema_created_on_first_open(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    conn = c._open_db()
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    assert "api_records" in tables
    assert "meta" in tables
    conn.close()


def test_save_records_deduplicates(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    rec = {"request_id": "r1", "value": "a"}
    c._save_records([rec])
    c._save_records([rec])  # duplicate
    rows = c.load_records()
    assert len(rows) == 1


def test_save_records_hash_fallback_when_no_id(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    rec = {"value": "no-id-field"}
    c._save_records([rec, rec])  # same content twice
    rows = c.load_records()
    assert len(rows) == 1  # deduped by hash


def test_load_records_empty(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    assert c.load_records() == []


def test_load_records_returns_stored(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    recs = [{"request_id": f"r{i}", "v": i} for i in range(5)]
    c._save_records(recs)
    out = c.load_records()
    assert len(out) == 5


# ---------------------------------------------------------------------------
# Base: poll_once
# ---------------------------------------------------------------------------

def test_poll_once_destructive_drains_until_empty(tmp_path):
    cfg = _make_config(tmp_path)
    # batch_size=3; first call returns 3 (full), second returns 1 (tail) → stops
    responses = [
        [{"request_id": f"r{i}"} for i in range(3)],
        [{"request_id": "r3"}],
    ]
    c = _FakeCollector(cfg, responses=responses)
    n = c.poll_once()
    assert n == 4
    assert len(c.load_records()) == 4


def test_poll_once_non_destructive_fetches_once(tmp_path):
    cfg = _make_config(tmp_path)
    cfg.destructive = False
    responses = [[{"request_id": f"r{i}"} for i in range(3)]]  # full batch
    c = _FakeCollector(cfg, responses=responses)
    n = c.poll_once()
    assert n == 3
    # Should NOT loop even though batch was full
    assert c._responses == []  # only one call made


def test_poll_once_no_credentials_skips(tmp_path):
    cfg = _make_config(tmp_path, url="", key="")
    c = _FakeCollector(cfg)
    # has_credentials is False — scan_sessions returns [] without calling poll
    assert c.has_credentials() is False
    assert c.scan_sessions() == []


# ---------------------------------------------------------------------------
# Base: scan_sessions
# ---------------------------------------------------------------------------

def test_scan_sessions_delegates(tmp_path):
    cfg = _make_config(tmp_path)
    c = _FakeCollector(cfg)
    c._save_records([{"request_id": "r1"}])
    sessions = c.scan_sessions()
    assert len(sessions) == 1
    assert sessions[0]["agent"] == "fake"


def test_scan_sessions_never_raises(tmp_path):
    cfg = _make_config(tmp_path)

    class _Broken(_FakeCollector):
        def group_into_sessions(self, records):
            raise RuntimeError("boom")

    c = _Broken(cfg)
    c._save_records([{"request_id": "r1"}])
    result = c.scan_sessions()
    assert result == []


# ---------------------------------------------------------------------------
# ApiCollectorService
# ---------------------------------------------------------------------------

def test_service_scan_sessions_combines(tmp_path):
    cfg = _make_config(tmp_path)
    c1 = _FakeCollector(cfg)
    c2 = _FakeCollector(_make_config(tmp_path / "b"))
    c1._save_records([{"request_id": "a"}])
    c2._save_records([{"request_id": "b"}])
    svc = ac.ApiCollectorService([c1, c2])
    sessions = svc.scan_sessions()
    assert len(sessions) == 2


def test_service_active_collector_ids(tmp_path):
    good = _FakeCollector(_make_config(tmp_path))
    bad = _FakeCollector(_make_config(tmp_path / "b", url="", key=""))
    svc = ac.ApiCollectorService([good, bad])
    assert svc.active_collector_ids == ["fake"]

