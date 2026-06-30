"""mcp-token-audit: measure MCP tool-schema token cost and plan deferred loading."""

from .core import (
    AuditReport,
    DeferResult,
    ToolCount,
    audit,
    build_defer_manifest,
    count_tokens,
    load_tools,
    serialize_tool,
)

__all__ = [
    "AuditReport",
    "DeferResult",
    "ToolCount",
    "audit",
    "build_defer_manifest",
    "count_tokens",
    "load_tools",
    "serialize_tool",
]

__version__ = "0.1.0"
