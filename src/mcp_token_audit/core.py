"""Core token-counting and defer-manifest logic for MCP tool schemas.

We treat a tool's wire-cost as the tokens of its *serialized definition*: the
name, the human-readable description, and the JSON ``inputSchema`` that the model
sees on every turn. That mirrors what an agent runtime injects into the system
prompt for each connected MCP server's ``tools/list`` response.

``tiktoken``'s ``cl100k_base`` is used as a documented, offline proxy for
Anthropic tokenization. It is not exact (different vendors, different BPE), but it
is deterministic and close enough to make relative before/after comparisons
meaningful -- which is the whole point of an audit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken

# A documented proxy for Anthropic tokenization. Anthropic does not ship a public
# local tokenizer; cl100k_base is the widely used stand-in for rough budgeting.
ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    # Cached: tiktoken downloads/loads the BPE vocab once per process.
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    """Return the token count of ``text`` under the proxy encoding."""
    return len(_encoder().encode(text))


def serialize_tool(tool: dict[str, Any]) -> str:
    """Serialize a single tool the way a runtime would expose it to the model.

    Name and description are plain text; the input schema is compact JSON. We sort
    keys so the serialization (and therefore the token count) is deterministic
    regardless of the source file's key order.
    """
    name = str(tool.get("name", ""))
    description = str(tool.get("description", ""))
    input_schema = tool.get("inputSchema", {})
    schema_json = json.dumps(input_schema, sort_keys=True, separators=(",", ":"))
    return f"{name}\n{description}\n{schema_json}"


@dataclass(frozen=True)
class ToolCount:
    name: str
    tokens: int

    def pct_of(self, total: int) -> float:
        return 0.0 if total == 0 else 100.0 * self.tokens / total


@dataclass(frozen=True)
class AuditReport:
    tools: list[ToolCount]
    context_window: int

    @property
    def total_tokens(self) -> int:
        return sum(t.tokens for t in self.tools)

    @property
    def pct_of_context(self) -> float:
        if self.context_window == 0:
            return 0.0
        return 100.0 * self.total_tokens / self.context_window


def load_tools(raw: Any) -> list[dict[str, Any]]:
    """Normalize parsed JSON into a list of tool dicts.

    Accepts either a bare JSON array of tools or a ``tools/list`` response object
    of the form ``{"tools": [...]}`` so users can paste either shape.
    """
    if isinstance(raw, dict) and "tools" in raw:
        raw = raw["tools"]
    if not isinstance(raw, list):
        raise ValueError("expected a JSON array of tools or an object with a 'tools' array")
    for i, tool in enumerate(raw):
        if not isinstance(tool, dict):
            raise ValueError(f"tool at index {i} is not an object")
    return raw


def audit(tools: list[dict[str, Any]], context_window: int = 200_000) -> AuditReport:
    """Count tokens for every tool, sorted from most to least expensive."""
    counts = [
        ToolCount(str(t.get("name", f"<unnamed-{i}>")), count_tokens(serialize_tool(t)))
        for i, t in enumerate(tools)
    ]
    counts.sort(key=lambda c: c.tokens, reverse=True)
    return AuditReport(tools=counts, context_window=context_window)


@dataclass(frozen=True)
class DeferResult:
    resident: list[str]
    deferred: list[str]
    before_tokens: int
    after_tokens: int
    manifest: dict[str, Any]

    @property
    def reduction_pct(self) -> float:
        if self.before_tokens == 0:
            return 0.0
        return 100.0 * (self.before_tokens - self.after_tokens) / self.before_tokens


def build_defer_manifest(
    tools: list[dict[str, Any]],
    keep: int | None = None,
    keep_tools: list[str] | None = None,
    context_window: int = 200_000,
) -> DeferResult:
    """Mark a small core resident and defer the rest.

    Core selection is the union of:
      * explicitly named tools (``keep_tools``), and
      * the ``keep`` most expensive tools by token cost.

    ``before`` is the token total if every tool stays resident; ``after`` is the
    total once only the core is resident. The deferred tools are still loadable
    on demand -- they just are not paid for on every turn.
    """
    report = audit(tools, context_window=context_window)
    token_by_name = {c.name: c.tokens for c in report.tools}

    named = set(keep_tools or [])
    unknown = named - set(token_by_name)
    if unknown:
        raise ValueError(f"unknown tool(s) in --keep-tools: {', '.join(sorted(unknown))}")

    # Core = named tools, plus the largest-value tools until we reach `keep`
    # total. Named tools count toward the budget, so `--keep 5` always yields a
    # core of at most 5 tools.
    core: set[str] = set(named)
    if keep is not None:
        for c in report.tools:  # already sorted most-expensive-first
            if len(core) >= keep:
                break
            core.add(c.name)

    resident = [c.name for c in report.tools if c.name in core]
    deferred = [c.name for c in report.tools if c.name not in core]

    before = report.total_tokens
    after = sum(token_by_name[n] for n in resident)

    manifest = {
        "encoding": ENCODING_NAME,
        "context_window": context_window,
        "before_resident_tokens": before,
        "after_resident_tokens": after,
        "reduction_pct": round(100.0 * (before - after) / before, 2) if before else 0.0,
        "tools": [
            {
                "name": c.name,
                "tokens": c.tokens,
                "defer_loading": c.name not in core,
            }
            for c in report.tools
        ],
    }
    return DeferResult(
        resident=resident,
        deferred=deferred,
        before_tokens=before,
        after_tokens=after,
        manifest=manifest,
    )
