"""Tests for the CLIProxyAPI usage log scanner (cliproxy_scan.py).

Covers:
  - Empty / missing file → no sessions, no crash
  - Malformed JSONL lines are skipped
  - Single record → one session
  - Same (api_key, source), close timestamps → merged into one session
  - Same (api_key, source), gap > 30 min → split into two sessions
  - Different api_key → separate sessions
  - Token aggregation excludes failed requests
  - Session id is stable (deterministic)
  - _client_label: sk-cpak-<label>-... extracts label; fallback to prefix
  - _credential_label: email extraction, UUID stripping
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import cliproxy_scan as cs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rec(
    *,
    timestamp: str = "2026-12-29T10:00:00Z",
    request_id: str = "req-001",
    api_key: str = "sk-cpak-hermes-abc123",
    source: str = "claude-5c7628a5-user@example.com.json",
    model: str = "claude-sonnet-4-6",
    provider: str = "anthropic",
    inp: int = 100,
    out: int = 200,
    cached: int = 0,
    reasoning: int = 0,
    failed: bool = False,
    latency_ms: int = 1000,
) -> dict:
    return {
        "timestamp": timestamp,
        "request_id": request_id,
        "api_key": api_key,
        "source": source,
        "model": model,
        "alias": model,
        "provider": provider,
        "tokens": {
            "input_tokens": inp,
            "output_tokens": out,
            "cached_tokens": cached,
            "reasoning_tokens": reasoning,
            "total_tokens": inp + out + cached + reasoning,
        },
        "failed": failed,
        "latency_ms": latency_ms,
        "endpoint": "POST /v1/chat/completions",
    }


def _write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# load_records
# ---------------------------------------------------------------------------

def test_load_records_missing_file(tmp_path):
    result = cs.load_records(tmp_path / "nope.jsonl")
    assert result == []


def test_load_records_empty_file(tmp_path):
    p = tmp_path / "usage.jsonl"
    p.write_text("")
    assert cs.load_records(p) == []


def test_load_records_skips_malformed_lines(tmp_path):
    p = tmp_path / "usage.jsonl"
    p.write_text('{"ok": 1}\nNOT JSON\n{"ok": 2}\n')
    result = cs.load_records(p)
    assert len(result) == 2
    assert result[0]["ok"] == 1
    assert result[1]["ok"] == 2


def test_load_records_all_valid(tmp_path):
    p = tmp_path / "usage.jsonl"
    recs = [_rec(request_id=f"req-{i}") for i in range(5)]
    _write_jsonl(p, recs)
    result = cs.load_records(p)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# group_into_sessions / scan_sessions
# ---------------------------------------------------------------------------

def test_no_records_returns_empty():
    assert cs.group_into_sessions([]) == []


def test_single_record_one_session():
    recs = [_rec()]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 1
    s = sessions[0]
    assert s["agent"] == "cliproxy"
    assert s["tokens"]["input"] == 100
    assert s["tokens"]["output"] == 200


def test_close_records_merged(tmp_path):
    """Two records 5 minutes apart → one session."""
    recs = [
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r1"),
        _rec(timestamp="2026-12-29T10:05:00Z", request_id="r2"),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 1
    assert sessions[0]["tokens"]["input"] == 200   # 100 + 100
    assert sessions[0]["cliproxy_requests"] == 2


def test_gap_splits_sessions():
    """Two records 31 minutes apart → two sessions."""
    recs = [
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r1"),
        _rec(timestamp="2026-12-29T10:31:00Z", request_id="r2"),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 2


def test_different_api_key_separate_sessions():
    recs = [
        _rec(api_key="sk-cpak-hermes-aaa", request_id="r1"),
        _rec(api_key="sk-cpak-claudecode-bbb", request_id="r2"),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 2
    labels = {s["cliproxy_client"] for s in sessions}
    assert labels == {"hermes", "claudecode"}


def test_different_source_separate_sessions():
    recs = [
        _rec(source="claude-aaa-user@example.com.json", request_id="r1"),
        _rec(source="antigravity-bbb.json", request_id="r2"),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 2


def test_failed_requests_excluded_from_tokens():
    recs = [
        _rec(request_id="r1", inp=100, out=200, failed=False),
        _rec(request_id="r2", inp=999, out=999, failed=True),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 1
    s = sessions[0]
    assert s["tokens"]["input"] == 100
    assert s["tokens"]["output"] == 200
    assert s["cliproxy_failed"] == 1


def test_session_id_is_stable():
    recs = [_rec(timestamp="2026-12-29T10:00:00Z", request_id="r1")]
    s1 = cs.group_into_sessions(recs)[0]["id"]
    s2 = cs.group_into_sessions(recs)[0]["id"]
    assert s1 == s2
    assert s1.startswith("cliproxy-")


def test_sessions_sorted_newest_first():
    recs = [
        _rec(timestamp="2026-12-29T09:00:00Z", request_id="r1",
             api_key="sk-cpak-a-x"),
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r2",
             api_key="sk-cpak-b-x"),
    ]
    sessions = cs.group_into_sessions(recs)
    assert len(sessions) == 2
    ts0 = sessions[0]["timestamp"].timestamp()
    ts1 = sessions[1]["timestamp"].timestamp()
    assert ts0 >= ts1


def test_scan_sessions_end_to_end(tmp_path, monkeypatch):
    p = tmp_path / "usage.jsonl"
    recs = [
        _rec(timestamp="2026-12-29T10:00:00Z", request_id="r1"),
        _rec(timestamp="2026-12-29T10:05:00Z", request_id="r2"),
    ]
    _write_jsonl(p, recs)
    sessions = cs.scan_sessions(p)
    assert len(sessions) == 1
    assert sessions[0]["agent"] == "cliproxy"


# ---------------------------------------------------------------------------
# _client_label
# ---------------------------------------------------------------------------

def test_client_label_sk_cpak_prefix():
    assert cs._client_label("sk-cpak-hermes-abc123def") == "hermes"


def test_client_label_sk_cpak_claudecode():
    assert cs._client_label("sk-cpak-claudecode-xyz") == "claudecode"


def test_client_label_no_prefix_fallback():
    label = cs._client_label("abcdefghij")
    assert label == "abcdefgh…"


def test_client_label_short_key():
    label = cs._client_label("abc")
    assert label == "abc"


def test_client_label_non_string():
    assert cs._client_label(None) == "unknown"


# ---------------------------------------------------------------------------
# _credential_label
# ---------------------------------------------------------------------------

def test_credential_label_with_email():
    label = cs._credential_label("claude-5c7628a5-user@example.com.json")
    assert "user@example.com" in label
    assert "claude" in label


def test_credential_label_no_email():
    label = cs._credential_label("antigravity-deadbeef1234.json")
    assert "antigravity" in label


def test_credential_label_empty():
    assert cs._credential_label("") == "unknown"


def test_credential_label_no_json_suffix():
    label = cs._credential_label("some-credential")
    assert label  # just doesn't crash
