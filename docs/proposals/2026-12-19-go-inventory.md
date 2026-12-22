# Go inventory pilot

[Design proposals](./README.md) · [Epic #301](https://github.com/cleanunicorn/drove/issues/301) · [Build and rollback](https://github.com/cleanunicorn/drove/blob/v0.54.0/go/README.md)

**Outcome on 2026-12-22** — Removed. The Go reader and the `drove-helper`
binary were never enabled by default, and keeping two implementations in step
cost more in tests and CI than the pilot returned. Python is the only reader.
The rest of this page records the pilot as it stood.

**Decision on 2026-12-19** — Keep the single-scan Python implementation as
the default. Retain the Go reader as an opt-in developer experiment for
`drove models list` while macOS validation is pending. The installer and the
server stay unchanged.

## Linux results

The original CLI traversed the store twice. Collecting both lists in a single
Python scan reduced median command time by 28.9% on 1,000 models. Go saved a
further 24.2% over that baseline. For 10 models, Go added 2.8 ms to the median
and 24.3 ms to the 95th percentile.

| Models | Reader | CLI median (ms) | CLI p95 (ms) | Scan median (ms) | Peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Original | 320.0 | 328.4 | 0.02 | 56.6 |
| 0 | Python | 321.5 | 338.3 | 0.01 | 56.7 |
| 0 | Go | 325.6 | 347.1 | 2.81 | 59.6 |
| 10 | Original | 332.4 | 339.8 | 7.07 | 56.6 |
| 10 | Python | 327.3 | 331.4 | 3.56 | 56.8 |
| 10 | Go | 330.0 | 355.8 | 4.28 | 58.5 |
| 1,000 | Original | 1,266.8 | 1,286.5 | 723.42 | 60.7 |
| 1,000 | Python | 900.9 | 919.5 | 365.51 | 60.8 |
| 1,000 | Go | 682.5 | 706.4 | 143.95 | 64.8 |

[Raw samples and first runs](./2026-12-19-go-inventory.json) ·
[Reproduction commands](https://github.com/cleanunicorn/drove/blob/v0.54.0/go/README.md#reproduce-the-benchmark)

This run used Linux x86-64 on an AMD Ryzen 9 3900X, Python 3.14.4 and Go
1.27.5. Each variant ran once before 30 measured repetitions. Each directory
held one four-byte placeholder. These figures describe local directory
listing with a warm filesystem cache. They say nothing about inference speed.
The repeated CLI calls produced identical output without fallback warnings.
Memory was sampled separately across the CLI and its child processes.

## What would justify switching the default?

The epic proposes at least a 20% reduction in median command time on the
large fixture and at most a 5% increase in p95 on small fixtures on both
Linux and macOS, with matching results. The 10-model p95 rose by 7.3% on
Linux. With 30 samples, p95 is the second slowest observation. Repeat this
measurement on a quiet machine before attributing the entire change to Go.
The Apple Silicon binary cross-compiles. Native macOS results are outstanding.

Shipping Go would also require building and distributing a helper per
platform. The Linux development binary was 4,961,428 bytes. The two readers
must agree on file precedence, shards, aliases and manifests. The model
inventory maintainers should run the shared fixtures whenever those rules
change. Revisit the maintenance cost after collecting the second platform's
results. A default change would require a separate packaging decision.

## Boundaries for future ports

1. Pick one caller with a measurable outcome. Establish a Python baseline
   after eliminating redundant work. Keep the existing public interface.
2. Give the candidate a private versioned contract and fixtures shared with
   the reference implementation. Run the candidate directly in CI so fallback
   cannot mask failures.
3. For pure reads, add an opt-in comparison that returns Python results, then
   a separate opt-in replacement. Exercise errors and rollback before timing.
   For inventory, unsetting `DROVE_INVENTORY_IMPL` restores Python on the
   next invocation even with the helper installed.
4. Record the end-to-end benefit and cost for this caller. Keep the next
   decision independent. The inventory fallback applies only to reads.
   Never replay a mutation or a partially delivered stream. Any future
   supervisor trial must keep a single owner of each backend.
