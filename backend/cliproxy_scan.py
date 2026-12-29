"""CLIProxyAPI usage log scanner.

Reads the append-only JSONL written by the ``airoute-usage-logger`` sidecar
(``/data/cliproxy/usage.jsonl`` inside the ai-routing data volume, bind-mounted
read-only into the tokentelemetry backend container at ``CLIPROXY_USAGE_LOG``).

Each line is one per-request record from the CLIProxyAPI management usage queue:
  {
    "timestamp": "2026-12-29T12:34:56Z",
    "request_id": "req-abc123",
    "model": "claude-sonnet-4-6",
    "alias": "claude-sonnet-4-6",
    "provider": "anthropic",
    "source": "claude-5c7628a5-user@example.com.json",   # credential filename
    "api_key": "sk-cpak-hermes",                          # client key (identifies tool)
    "tokens": {"input_tokens": 150, "output_tokens": 450,
                "reasoning_tokens": 0, "cached_tokens": 0, "total_tokens": 600},
    "failed": false,
    "latency_ms": 1234,
    "endpoint": "POST /v1/chat/completions"
  }

Records are grouped into sessions by (api_key, source) with a 30-minute
inactivity gap splitting consecutive sessions.  The resulting session dicts
match the shape expected by ``_scan_sessions_sync()`` in main.py.

Environment:
  CLIPROXY_USAGE_LOG   Path to the JSONL file (default /data/cliproxy/usage.jsonl)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

USAGE_LOG_PATH: Path = Path(
    os.environ.get("CLIPROXY_USAGE_LOG", "/data/cliproxy/usage.jsonl")
)

# Two requests separated by more than this many seconds start a new session.
SESSION_GAP_SECS: int = 30 * 60  # 30 minutes


def _parse_ts(ts_str: str) -> Optional[datetime]:
    """Parse an RFC 3339 timestamp string into a timezone-aware datetime."""
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _client_label(api_key: str) -> str:
    """Map a CLIProxyAPI client api_key to a human-readable label.

    Keys are set in the ai-routing env file as CLIPROXY_KEY_<LABEL>=<value>.
    We receive the value here, not the label, so we use a prefix convention:
      sk-cpak-<label>-...  → label
    Anything else falls back to the first 8 chars of the key (not sensitive —
    these are proxy access keys, not upstream provider keys).
    """
    if not isinstance(api_key, str):
        return "unknown"
    prefix = "sk-cpak-"
    if api_key.startswith(prefix):
        rest = api_key[len(prefix):]
        label = rest.split("-")[0]
        if label:
            return label
    # Fallback: first 8 chars — enough to distinguish clients, not enough to
    # reconstruct the full key.
    return (api_key[:8] + "…") if len(api_key) > 8 else api_key


def load_records(path: Path = USAGE_LOG_PATH) -> List[Dict[str, Any]]:
    """Read and parse all valid JSONL records from *path*.

    Malformed lines are silently skipped so a partial write never aborts the
    scan.  Returns an empty list when the file is absent.
    """
    records: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records


def group_into_sessions(
    records: List[Dict[str, Any]],
    gap_secs: int = SESSION_GAP_SECS,
) -> List[Dict[str, Any]]:
    """Group per-request records into sessions and return session dicts.

    Grouping key: (api_key, source) — one logical session per client tool
    per credential.  A gap > *gap_secs* between consecutive requests in the
    same group starts a new session.

    Returns a list of session dicts compatible with the ``_scan_sessions_sync``
    shape used throughout main.py:
      id, agent, project, timestamp, display, tokens, cost, model, mcp_tools,
      artifacts, source_subtype, cliproxy_client, cliproxy_source
    """
    # Bucket by (api_key, source)
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (rec.get("api_key", ""), rec.get("source", ""))
        buckets.setdefault(key, []).append(rec)

    sessions: List[Dict[str, Any]] = []
    for (api_key, source), recs in buckets.items():
        # Sort by timestamp within each bucket
        def _ts_key(r: Dict[str, Any]) -> float:
            dt = _parse_ts(r.get("timestamp", ""))
            return dt.timestamp() if dt else 0.0

        recs_sorted = sorted(recs, key=_ts_key)

        # Split on gaps
        current_group: List[Dict[str, Any]] = []
        last_ts: float = 0.0

        def _flush(group: List[Dict[str, Any]]) -> None:
            if not group:
                return
            sessions.append(_make_session(group, api_key, source))

        for rec in recs_sorted:
            ts = _ts_key(rec)
            if current_group and (ts - last_ts) > gap_secs:
                _flush(current_group)
                current_group = []
            current_group.append(rec)
            last_ts = ts

        _flush(current_group)

    # Sort all sessions newest-first
    sessions.sort(key=lambda s: s["timestamp"], reverse=True)
    return sessions


def _make_session(
    recs: List[Dict[str, Any]],
    api_key: str,
    source: str,
) -> Dict[str, Any]:
    """Aggregate a list of same-session records into one session dict."""
    def _ts_key(r: Dict[str, Any]) -> float:
        dt = _parse_ts(r.get("timestamp", ""))
        return dt.timestamp() if dt else 0.0

    ts_values = [_ts_key(r) for r in recs]
    start_ts = min(ts_values)
    end_ts   = max(ts_values)
    end_dt   = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    # Token aggregation — only successful requests count toward token totals
    inp = out = cached = reasoning = total = 0
    models_seen: List[str] = []
    fail_count = 0
    for rec in recs:
        if rec.get("failed"):
            fail_count += 1
            continue
        tok = rec.get("tokens") or {}
        inp       += tok.get("input_tokens",     0) or 0
        out       += tok.get("output_tokens",    0) or 0
        cached    += tok.get("cached_tokens",    0) or 0
        reasoning += tok.get("reasoning_tokens", 0) or 0
        total     += tok.get("total_tokens",     0) or 0
        m = rec.get("model") or rec.get("alias") or ""
        if m and m not in models_seen:
            models_seen.append(m)

    model = models_seen[0] if models_seen else None

    # Stable session id from start timestamp + api_key + source
    import hashlib
    sid_raw = f"cliproxy:{start_ts:.0f}:{api_key}:{source}"
    sid = "cliproxy-" + hashlib.sha1(sid_raw.encode()).hexdigest()[:16]

    client_label = _client_label(api_key)
    # Strip the .json suffix and email portion from the credential filename to
    # get a readable project label: "claude-5c7628a5-user@example.com.json"
    # → "claude (user@example.com)"
    project = _credential_label(source)

    n_req = len(recs)
    display = (
        f"{n_req} request{'s' if n_req != 1 else ''} via {client_label}"
        + (f" ({fail_count} failed)" if fail_count else "")
    )

    return {
        "id":               sid,
        "agent":            "cliproxy",
        "project":          project,
        "timestamp":        end_dt,
        "display":          display,
        "text":             display,
        "tokens": {
            "input":    inp,
            "output":   out,
            "cached":   cached,
            "reasoning": reasoning,
            "total":    total,
        },
        "cost":             None,   # tokentelemetry will price from model+tokens
        "model":            model,
        "mcp_tools":        [],
        "artifacts":        [],
        # Extra fields for the cliproxy detail view
        "source_subtype":   client_label,
        "cliproxy_client":  client_label,
        "cliproxy_source":  source,
        "cliproxy_requests": n_req,
        "cliproxy_failed":  fail_count,
        "stub":             False,
    }


def _credential_label(source: str) -> str:
    """Turn a credential filename into a readable project label.

    "claude-5c7628a5-user@example.com.json" → "claude (user@example.com)"
    "antigravity-deadbeef....json"          → "antigravity"
    """
    name = source.removesuffix(".json") if source else source
    if not name:
        return "unknown"
    # Find an email in the filename
    import re
    m = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", name)
    if m:
        # Strip the email and trailing/leading punctuation to get the provider
        provider = re.sub(r"[-_]*" + re.escape(m.group()) + r"[-_]*", "", name).strip("-_")
        # Drop any UUID-like segment
        provider = re.sub(r"-[0-9a-f]{6,}", "", provider).strip("-")
        return f"{provider} ({m.group()})" if provider else m.group()
    # No email — strip UUID suffix
    name = re.sub(r"-[0-9a-f]{8,}.*$", "", name)
    return name


def scan_sessions(path: Path = USAGE_LOG_PATH) -> List[Dict[str, Any]]:
    """Entry point for main.py: return a list of session dicts."""
    records = load_records(path)
    if not records:
        return []
    return group_into_sessions(records)
