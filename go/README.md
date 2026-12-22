# Drove Go module

[Docs](../docs/README.md) · [Architecture](../docs/architecture.md) · [Proxy design](../docs/proposals/2026-12-20-go-proxy.md)

This module holds `drove-proxy`, the default streaming HTTP/SSE proxy behind
`drove serve`. It uses only the Go standard library. The Python package bundles
these sources and builds them on first use with Go 1.25 or newer.

```bash
go -C go vet ./...
go -C go test -race ./...
make build-go-proxy
```

The terminal client behind `drove chat` is a separate module in
[`go/chat`](./chat/README.md).
