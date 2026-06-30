"""Tests for token counting and defer-manifest math. No network/keys required.

tiktoken caches its BPE vocab after the first download; CI has network for that
one-time fetch. None of these tests call an LLM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_token_audit.core import (
    audit,
    build_defer_manifest,
    count_tokens,
    load_tools,
    serialize_tool,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _tool(name: str, desc: str = "", schema: dict | None = None) -> dict:
    return {"name": name, "description": desc, "inputSchema": schema or {"type": "object"}}


def test_count_tokens_is_deterministic_and_positive():
    text = "the quick brown fox"
    first = count_tokens(text)
    second = count_tokens(text)
    assert first == second
    assert first > 0


def test_count_tokens_known_value():
    # cl100k_base is a fixed vocabulary, so this is a stable regression anchor.
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0


def test_serialize_is_order_independent():
    a = {"name": "x", "description": "d", "inputSchema": {"a": 1, "b": 2}}
    b = {"inputSchema": {"b": 2, "a": 1}, "name": "x", "description": "d"}
    assert serialize_tool(a) == serialize_tool(b)


def test_audit_sorts_by_tokens_desc():
    tools = [
        _tool("small", "hi"),
        _tool("big", "a much longer description " * 20),
        _tool("mid", "medium length description here"),
    ]
    report = audit(tools)
    token_values = [t.tokens for t in report.tools]
    assert token_values == sorted(token_values, reverse=True)
    assert report.tools[0].name == "big"
    assert report.total_tokens == sum(token_values)


def test_audit_pct_of_context():
    tools = [_tool("a", "x")]
    report = audit(tools, context_window=1000)
    expected = 100.0 * report.total_tokens / 1000
    assert report.pct_of_context == pytest.approx(expected)


def test_defer_keep_n_reduces_resident_tokens():
    raw = json.loads((EXAMPLES / "github-like.json").read_text())
    tools = load_tools(raw)
    result = build_defer_manifest(tools, keep=3)

    assert len(result.resident) == 3
    assert len(result.deferred) == len(tools) - 3
    # Before counts everything; after only the resident core.
    assert result.before_tokens > result.after_tokens
    assert result.after_tokens == sum(
        t["tokens"] for t in result.manifest["tools"] if not t["defer_loading"]
    )
    # Math sanity: reduction matches the manifest's recorded value.
    assert result.reduction_pct == pytest.approx(result.manifest["reduction_pct"], abs=0.01)
    assert 0 < result.reduction_pct < 100


def test_defer_before_equals_full_audit_total():
    tools = load_tools(json.loads((EXAMPLES / "github-like.json").read_text()))
    result = build_defer_manifest(tools, keep=2)
    full = audit(tools)
    assert result.before_tokens == full.total_tokens


def test_defer_keep_tools_forces_named_resident():
    tools = load_tools(json.loads((EXAMPLES / "small-server.json").read_text()))
    result = build_defer_manifest(tools, keep_tools=["list_alerts"])
    assert result.resident == ["list_alerts"]
    assert "list_alerts" not in result.deferred
    # Manifest marks exactly the non-core tools as deferred.
    deferred = {t["name"] for t in result.manifest["tools"] if t["defer_loading"]}
    assert "list_alerts" not in deferred
    assert deferred == set(result.deferred)


def test_defer_union_of_keep_and_keep_tools():
    tools = load_tools(json.loads((EXAMPLES / "github-like.json").read_text()))
    # keep=2 means a core of size 2; one slot is forced to a cheap named tool.
    result = build_defer_manifest(tools, keep=2, keep_tools=["create_branch"])
    assert "create_branch" in result.resident
    assert len(result.resident) == 2


def test_defer_unknown_keep_tool_raises():
    tools = load_tools(json.loads((EXAMPLES / "small-server.json").read_text()))
    with pytest.raises(ValueError, match="unknown tool"):
        build_defer_manifest(tools, keep_tools=["does_not_exist"])


def test_load_tools_accepts_array_and_object():
    arr = [_tool("a"), _tool("b")]
    assert load_tools(arr) == arr
    assert load_tools({"tools": arr}) == arr


def test_load_tools_rejects_bad_shapes():
    with pytest.raises(ValueError):
        load_tools("not a list")
    with pytest.raises(ValueError):
        load_tools([1, 2, 3])


def test_empty_array_edge_case():
    report = audit([])
    assert report.total_tokens == 0
    assert report.pct_of_context == 0.0
    assert report.tools == []


def test_single_tool_edge_case():
    report = audit([_tool("only", "just one tool")])
    assert len(report.tools) == 1
    assert report.tools[0].pct_of(report.total_tokens) == pytest.approx(100.0)


def test_defer_empty_array():
    result = build_defer_manifest([], keep=3)
    assert result.before_tokens == 0
    assert result.after_tokens == 0
    assert result.reduction_pct == 0.0
