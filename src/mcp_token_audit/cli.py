"""Command-line interface for mcp-token-audit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .core import AuditReport, audit, build_defer_manifest, load_tools


def _read_tools(path: str) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return load_tools(raw)


def _print_count_table(report: AuditReport) -> None:
    total = report.total_tokens
    name_w = max((len(t.name) for t in report.tools), default=4)
    name_w = max(name_w, len("tool"))
    print(f"{'tool':<{name_w}}  {'tokens':>8}  {'% total':>8}")
    print(f"{'-' * name_w}  {'-' * 8}  {'-' * 8}")
    for t in report.tools:
        print(f"{t.name:<{name_w}}  {t.tokens:>8}  {t.pct_of(total):>7.1f}%")
    print(f"{'-' * name_w}  {'-' * 8}  {'-' * 8}")
    print(f"{'TOTAL':<{name_w}}  {total:>8}  {'':>8}")
    print(
        f"\nGrand total: {total:,} tokens "
        f"= {report.pct_of_context:.1f}% of a {report.context_window:,}-token context window"
    )


def _write_csv(report: AuditReport, out: str) -> None:
    total = report.total_tokens
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tool", "tokens", "pct_of_total"])
        for t in report.tools:
            writer.writerow([t.name, t.tokens, f"{t.pct_of(total):.2f}"])


def _cmd_count(args: argparse.Namespace) -> int:
    tools = _read_tools(args.schemas)
    report = audit(tools, context_window=args.context_window)
    _print_count_table(report)
    if args.csv:
        _write_csv(report, args.csv)
        print(f"\nWrote per-tool CSV to {args.csv}")
    return 0


def _cmd_defer(args: argparse.Namespace) -> int:
    if args.keep is None and not args.keep_tools:
        print("error: provide --keep N and/or --keep-tools a,b,c", file=sys.stderr)
        return 2
    tools = _read_tools(args.schemas)
    keep_tools = None
    if args.keep_tools:
        keep_tools = [t.strip() for t in args.keep_tools.split(",") if t.strip()]
    result = build_defer_manifest(
        tools,
        keep=args.keep,
        keep_tools=keep_tools,
        context_window=args.context_window,
    )

    resident_names = ", ".join(result.resident) or "(none)"
    print(f"Resident (core):  {len(result.resident)} tools -> {resident_names}")
    print(f"Deferred:         {len(result.deferred)} tools")
    print()
    print(f"BEFORE (all resident): {result.before_tokens:,} tokens")
    print(f"AFTER  (core only):    {result.after_tokens:,} tokens")
    print(f"Reduction:             {result.reduction_pct:.1f}%")

    Path(args.out).write_text(json.dumps(result.manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote manifest to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-token-audit",
        description="Measure the token cost of MCP tool schemas and plan deferred loading.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_count = sub.add_parser("count", help="Count tokens per tool definition.")
    p_count.add_argument("schemas", help="Path to a tools/list-style JSON file.")
    p_count.add_argument("--csv", help="Write per-tool rows to this CSV file.")
    p_count.add_argument(
        "--context-window",
        type=int,
        default=200_000,
        help="Context window size for the % calculation (default: 200000).",
    )
    p_count.set_defaults(func=_cmd_count)

    p_defer = sub.add_parser("defer", help="Emit a defer_loading manifest keeping a small core.")
    p_defer.add_argument("schemas", help="Path to a tools/list-style JSON file.")
    p_defer.add_argument("--keep", type=int, help="Keep the N most expensive tools resident.")
    p_defer.add_argument("--keep-tools", help="Comma-separated tool names to force resident.")
    p_defer.add_argument("--out", default="defer-manifest.json", help="Manifest output path.")
    p_defer.add_argument("--context-window", type=int, default=200_000)
    p_defer.set_defaults(func=_cmd_defer)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
