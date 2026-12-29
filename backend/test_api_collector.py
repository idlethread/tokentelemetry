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

"""Tests for ClipProxyApiCollector and the CLIProxyAPI integration.

Covers:
  ClipProxyApiCollector:
    - fetch_url builds the right path and count param
    - request_headers sets Authorization Bearer
    - has_credentials: True when both url and key set, False otherwise
    - group_into_sessions: single record -> one session
    - group_into_sessions: gap <30 min -> merged; gap >30 min -> split
    - group_into_sessions: different api_key -> separate sessions
    - group_into_sessions: failed requests excluded from tokens
    - group_into_sessions: session id stable
    - group_into_sessions: sorted newest-first
    - _client_label / _credential_label
    - _cliproxy_config_from_env reads env vars
    - default_api_collector_service includes cliproxy
"""

# ---------------------------------------------------------------------------
# ClipProxyApiCollector
# ---------------------------------------------------------------------------

def _cpa_config(tmp_path, url="http://127.0.0.1:8081", key="mgmt-key"):
    return ac.ApiCollectorConfig(
        base_url=url, api_key=key,
        db_path=tmp_path / "cpa.db",
        batch_size=5,
    )


def _rec(
    *,
    timestamp="2026-12-29T10:00:00Z",
    request_id="req-001",
    api_key="sk-cpak-hermes-abc",
    source="claude-5c7628a5-user@example.com.json",
    model="claude-sonnet-4-6",
    inp=100, out=200, cached=0, reasoning=0,
    failed=False,
):
    return {
        "timestamp": timestamp,
        "request_id": request_id,
        "api_key": api_key,
        "source": source,
        "model": model,
        "alias": model,
        "provider": "anthropic",
        "tokens": {
            "input_tokens": inp, "output_tokens": out,
            "cached_tokens": cached, "reasoning_tokens": reasoning,
            "total_tokens": inp + out + cached + reasoning,
        },
        "failed": failed,
        "latency_ms": 1000,
        "endpoint": "POST /v1/chat/completions",
    }


def test_cpa_fetch_url(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    url = c.fetch_url()
    assert "/v8/management/observability/usage/queue" in url
    assert "count=5" in url


def test_cpa_request_headers(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path, key="mykey"))
    assert c.request_headers() == {"Authorization": "Bearer mykey"}


def test_cpa_has_credentials_true(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    assert c.has_credentials() is True


def test_cpa_has_credentials_false_no_key(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path, key=""))
    assert c.has_credentials() is False


def test_cpa_has_credentials_false_no_url(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path, url=""))
    assert c.has_credentials() is False


def test_cpa_single_record_one_session(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    sessions = c.group_into_sessions([_rec()])
    assert len(sessions) == 1
    s = sessions[0]
    assert s["agent"] == "cliproxy"
    assert s["tokens"]["input"] == 100
    assert s["tokens"]["output"] == 200


def test_cpa_close_records_merged(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r1"),
        _rec(timestamp="2026-12-29T10:05:00Z", request_id="r2"),
    ]
    sessions = c.group_into_sessions(recs)
    assert len(sessions) == 1
    assert sessions[0]["cliproxy_requests"] == 2
    assert sessions[0]["tokens"]["input"] == 200


def test_cpa_gap_splits_sessions(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r1"),
        _rec(timestamp="2026-12-29T10:31:00Z", request_id="r2"),
    ]
    assert len(c.group_into_sessions(recs)) == 2


def test_cpa_different_api_key_separate_sessions(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [
        _rec(api_key="sk-cpak-hermes-aaa", request_id="r1"),
        _rec(api_key="sk-cpak-claudecode-bbb", request_id="r2"),
    ]
    sessions = c.group_into_sessions(recs)
    assert len(sessions) == 2
    labels = {s["cliproxy_client"] for s in sessions}
    assert labels == {"hermes", "claudecode"}


def test_cpa_failed_excluded_from_tokens(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [
        _rec(request_id="r1", inp=100, out=200, failed=False),
        _rec(request_id="r2", inp=999, out=999, failed=True),
    ]
    sessions = c.group_into_sessions(recs)
    assert sessions[0]["tokens"]["input"] == 100
    assert sessions[0]["cliproxy_failed"] == 1


def test_cpa_session_id_stable(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [_rec(timestamp="2026-12-29T10:00:00Z")]
    id1 = c.group_into_sessions(recs)[0]["id"]
    id2 = c.group_into_sessions(recs)[0]["id"]
    assert id1 == id2
    assert id1.startswith("cliproxy-")


def test_cpa_sessions_newest_first(tmp_path):
    c = ac.ClipProxyApiCollector(_cpa_config(tmp_path))
    recs = [
        _rec(timestamp="2026-12-29T09:00:00Z", request_id="r1",
             api_key="sk-cpak-a-x"),
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r2",
             api_key="sk-cpak-b-x"),
    ]
    sessions = c.group_into_sessions(recs)
    assert sessions[0]["timestamp"].timestamp() >= sessions[1]["timestamp"].timestamp()


def test_cpa_env_config(monkeypatch):
    monkeypatch.setenv("CLIPROXY_MGMT_URL", "http://10.0.0.1:8081")
    monkeypatch.setenv("CLIPROXY_MGMT_KEY", "envkey")
    monkeypatch.setenv("CLIPROXY_POLL_SECS", "60")
    monkeypatch.setenv("CLIPROXY_BATCH_SIZE", "50")
    cfg = ac._cliproxy_config_from_env()
    assert cfg.base_url == "http://10.0.0.1:8081"
    assert cfg.api_key == "envkey"
    assert cfg.poll_interval_secs == 60
    assert cfg.batch_size == 50


def test_cpa_env_config_missing(monkeypatch):
    for v in ("CLIPROXY_MGMT_URL", "CLIPROXY_MGMT_KEY"):
        monkeypatch.delenv(v, raising=False)
    cfg = ac._cliproxy_config_from_env()
    assert cfg.base_url == ""
    assert cfg.api_key == ""
    c = ac.ClipProxyApiCollector(cfg)
    assert c.has_credentials() is False


def test_client_label_sk_cpak():
    assert ac._client_label("sk-cpak-hermes-abc123") == "hermes"


def test_client_label_fallback():
    label = ac._client_label("abcdefghij")
    assert label == "abcdefgh…"


def test_credential_label_with_email():
    label = ac._credential_label("claude-5c7628a5-user@example.com.json")
    assert "user@example.com" in label


def test_credential_label_no_email():
    label = ac._credential_label("antigravity-deadbeef1234.json")
    assert "antigravity" in label


def test_default_service_has_cliproxy():
    svc = ac.default_api_collector_service()
    ids = [c.collector_id for c in svc._collectors]
    assert "cliproxy" in ids
