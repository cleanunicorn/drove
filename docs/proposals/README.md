# Design proposals

[Docs](../README.md) / Design proposals

These documents describe proposed changes and their tradeoffs. They are not
references for shipped behavior; use [Architecture](../architecture.md) for
the current design.

| Proposal | Topic |
| --- | --- |
| [Coding harness](./2026-12-31-coding-harness.md) | Preserve failed checks, return complete functions and [remove redundant work](./2026-12-31-coding-harness.md#what-to-remove) |
| [Blood GGUF reader](./2026-12-27-blood-gguf.md) | Compare Blood, Go and Python on GGUF metadata and `drove models config` (not shipped) |
| [Go streaming proxy pilot](./2026-12-20-go-proxy.md) | Go HTTP/SSE data plane over a private Python control plane (now the only proxy) |
| [Chat terminal benchmark](./2026-12-19-tui-benchmark.md) | Compare Drove Chat, minimal Textual and Go with Bubble Tea |
| [Go inventory pilot](./2026-12-19-go-inventory.md) | Compare a reversible Go reader with single-scan Python (removed) |
| [ACP agent](./2026-12-12-acp-agent.md) | Run drove chat in bb and other ACP clients |
| [Backend adapter](./2026-08-24-backend-adapter.md) | Extract backend-specific behavior from the server manager |
| [SSE delta parsing](./2026-09-28-sse-delta-parsing.md) | Share event parsing across the proxy, observation, and TUI code |

[Docs](../README.md) · [Architecture](../architecture.md) · [Contributing](../contributing.md)
