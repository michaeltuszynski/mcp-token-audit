# mcp-token-audit

Measure the token cost of MCP server tool schemas and generate a `defer_loading` manifest that keeps a small core resident and defers the rest.

An agent connected to five MCP servers can burn tens of thousands of tokens on tool *definitions* before it reads the first word of your request. Those definitions are re-sent on every turn, so the cost is paid over and over. This tool counts the per-tool token cost of a server's `tools/list` output, shows you what fraction of the context window it eats, and produces a manifest that marks a small high-value core resident while deferring everything else to on-demand loading.

Backs the post: [Loading Tool Schemas on Demand Is How Agents Scale](https://www.mpt.solutions/loading-tool-schemas-on-demand-is-how-agents-scale/) on [The Cloud Codex](https://www.mpt.solutions).

[![CI](https://github.com/michaeltuszynski/mcp-token-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/michaeltuszynski/mcp-token-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .          # or: uv pip install -e .
```

Python 3.12+. The only runtime dependency is [`tiktoken`](https://github.com/openai/tiktoken), which downloads its BPE vocabulary once and caches it.

## Quickstart

Runs offline against the bundled example (no API key needed):

```bash
mcp-token-audit count examples/github-like.json
```

```
tool                          tokens   % total
--------------------------  --------  --------
search_repositories              201      6.5%
create_release                   175      5.7%
create_webhook                   161      5.2%
...
--------------------------  --------  --------
TOTAL                           3096

Grand total: 3,096 tokens = 1.5% of a 200,000-token context window
```

Now generate a defer manifest that keeps only the four most valuable tools resident:

```bash
mcp-token-audit defer examples/github-like.json --keep 4 --out defer-manifest.json
```

```
Resident (core):  4 tools -> search_repositories, create_release, create_webhook, create_or_update_file
Deferred:         22 tools

BEFORE (all resident): 3,096 tokens
AFTER  (core only):    693 tokens
Reduction:             77.6%
```

The same idea applied to five real servers is the post's 77K → 8.7K result: most of the bytes live in tools the agent rarely calls.

## How it works

A tool's wire-cost is the tokens of its **serialized definition** — name, description, and the JSON `inputSchema` the model sees every turn:

```python
from mcp_token_audit import audit, build_defer_manifest, load_tools

tools = load_tools(json.load(open("schemas.json")))   # array OR {"tools": [...]}
report = audit(tools, context_window=200_000)
print(report.total_tokens, f"{report.pct_of_context:.1f}%")

result = build_defer_manifest(tools, keep=4)           # core = 4 priciest tools
print(result.before_tokens, "->", result.after_tokens, f"({result.reduction_pct:.0f}% off)")
```

Token counting uses `tiktoken`'s `cl100k_base` encoding as a **documented, offline proxy** for Anthropic tokenization — deterministic and close enough to make relative before/after comparisons meaningful.

Core selection in `defer` is the union of:

- tools named explicitly with `--keep-tools a,b,c`, and
- the `--keep N` most expensive tools by token count.

Everything outside the core is marked `defer_loading: true` in the manifest. Deferred tools are still callable — your runtime loads their schema on demand the first time the agent reaches for one — they just stop being paid for on every turn.

### Auditing your OWN server

`schemas.json` is whatever your MCP server returns for a `tools/list` request — either a bare JSON array of tool objects or the full `{"tools": [...]}` response. Capture it however is convenient:

- From a running server over stdio/HTTP, send a `tools/list` JSON-RPC request and save the `result.tools` array.
- With the MCP Inspector, copy the Tools panel payload.
- From an agent framework, dump the tool list it assembled for the model.

Then point the tool at the file:

```bash
mcp-token-audit count my-server-tools.json --csv my-server.csv
mcp-token-audit defer my-server-tools.json --keep 5 --keep-tools search,read_file
```

## When NOT to use this

- **Below ~10K tokens of definitions, don't bother.** Deferred loading adds a discovery round-trip: the agent has to notice it needs a tool, request its schema, then call it. Under ~10K tokens of resident definitions that latency usually costs more than the context you'd reclaim. Audit first; defer only if the numbers justify it. (This is the post's own caveat.)
- **`tiktoken` is a proxy, not ground truth.** `cl100k_base` is not Anthropic's tokenizer. Counts are accurate enough for ranking tools and estimating reductions, but treat absolute totals as approximate; for exact accounting use the provider's own token-counting endpoint.
- **Token cost is one axis.** A tool that is small but called on every turn may belong in the core regardless of byte count; this tool ranks by size, so use `--keep-tools` to pin must-have tools.
- **It does not load anything for you.** The manifest is a plan. Actually deferring schemas requires runtime support for on-demand tool loading.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

Tests run fully offline and need no API key. `tiktoken` fetches its vocabulary once (CI has network for that one-time download); nothing in the suite calls an LLM.

## License

MIT — see [LICENSE](LICENSE).
