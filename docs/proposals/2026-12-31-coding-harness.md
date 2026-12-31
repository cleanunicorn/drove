# Faster coding tasks with verifiable results

[Design proposals](./README.md) · [Current harness](../harness.md) · [Coding benchmark](../commands/chat.md#coding-benchmark)

Research proposal, 31 December 2026. The baseline is Drove v0.65.0
(`c8024ce`). The measurements below use local files and simulated responses.
They establish what the model can see and what Drove records. The Qwen4
pilot and [validation runs](#qwen4-q4-validation) add live comparisons.

**Start by preserving failed checks and measuring time per solved task.**
Remove [duplicate work](#what-to-remove) before adding tools. Test whether
showing complete functions and omitting blocked tools saves model calls.
Both experiments can use the current tools and permission rules.

**Implementation status.** Drove now [retains unresolved checks](../commands/chat-tools.md#file-reads-and-verification),
filters unavailable tool definitions and removes the three sources of
duplicate work below. The [coding benchmark](../commands/chat.md#coding-benchmark)
includes the plan and long-file tasks, a short-read comparison and a report
that counts timeouts. Python range suggestions remain opt-in pending broader
model comparisons. The examples below describe the baseline.

**Qwen4 Q4 pilot.** A split preview hid the comparison on line 13 of
the long-file fixture. Qwen read lines 1–60 again on both the edit and
localization tasks. With a [preview around the search hit](../commands/chat-tools.md#what-the-model-receives),
each task needed one read. Both configurations passed both checks. The edit
took 83.3 seconds with split previews and 65.4 seconds with focused previews.
Localization took 114.0 and 86.2 seconds respectively. The server processed
5,662 and 4,381 uncached prompt tokens across the two tasks.

Each variant started a fresh local llama.cpp server with
`Qwen4-35B-A3B-Q4_K_M.gguf` from dealignai, six CPU threads, 8,192 context
tokens, temperature zero and seed 19. The edit ran first, then localization
on the same server, with 300 seconds per task excluding model load. This
was one pair of runs on the same fixture. The localization check grades
the file and symbol, unchanged source and tool errors. Broader task coverage
and repeated runs are needed to estimate the effect on real projects.

With an 80-second limit and a fresh server, the original split preview
timed out after a correct edit. The focused run finished in 64.7 seconds.
Moving the definition to line 91 exposed a limit of this approach. Qwen
asked for lines 85–100, then a second range containing line 103. It made
two reads even with the optional Python hint suggesting lines 91–103.
Both edits passed. Drove honors explicit ranges, so the preview change
doesn't affect these short reads.

With the simplified file schema, the same [tool array measurement](#3-advertise-only-usable-tools)
now gives 7,207 bytes for the full built-in set, 4,990 in interactive plan
mode and 4,234 for local headless chat without grants. These reductions of
2.9%, 32.8% and 43.0% apply to serialized tool definitions alone.

## Qwen4 Q4 validation

Keep focused file previews enabled for Qwen4 Q4. Both settings solved all
18 attempts in the [six-task validation suite](../commands/chat.md#coding-benchmark).
Focused previews reduced time per solve by 13.9%. Each long-file task
finished faster in all three pairs. No run timed out or needed compaction.

| Metric across three rounds | Split | Focused |
| --- | ---: | ---: |
| Seconds per solve | 79.14 | 68.17 |
| Zero cached tokens on first request, seconds per solve (13 attempts) | 89.00 | 75.25 |
| Cached prefix on first request, seconds per solve (5 attempts) | 53.51 | 49.77 |
| Median seconds | 79.26 | 67.59 |
| p95 seconds | 112.47 | 96.03 |
| Model requests | 95 | 73 |
| Tool calls | 114 | 91 |
| File reads | 45 | 39 |
| Prompt tokens processed | 37,636 | 33,336 |
| Cached prompt tokens across requests | 195,497 | 131,194 |
| Generated tokens | 9,204 | 7,317 |
| Expected failed checks followed by a pass | 3 | 3 |
| Other tool failures | 0 | 0 |

| Task | Split mean seconds | Focused mean seconds | Range of paired seconds saved |
| --- | ---: | ---: | ---: |
| Live sender quota | 106.44 | 87.12 | 8.82 to 26.33 |
| Delivery window | 41.84 | 44.30 | −2.78 to −2.18 |
| Expiry diagnosis | 87.79 | 69.01 | 15.27 to 20.59 |
| Page offsets | 105.98 | 84.94 | 16.98 to 25.82 |
| Email retry delay | 72.50 | 61.76 | 6.13 to 18.12 |
| Recovery after a failed check | 60.32 | 61.92 | −2.88 to −0.07 |

The two short tasks used identical tool counts and never triggered a
focused preview. Both ran slightly slower in the focused batches. Backend
prompt and generation time accounted for the differences. The observed
ranges describe three repetitions on the same fixtures, with no estimate
of how often these workloads occur in a real project.

The run used the same Q4_K_M model as the pilot, a Ryzen 9 3900X, 10 CPU
threads for generation, 12 for prompt processing, one slot, an 8,192-token
context, temperature zero, seed 19 and 150 seconds per attempt. Each attempt
started in a fresh directory. The server stayed loaded, with its slot cleared
before each group of six. Rounds 1 and 3 ran split first. Round 2 ran focused
first. The first task rotated between quota, diagnosis and retry delay.
The first request's cache usage came from the server log. The per-request
counts sum to the backend totals for every attempt. A later task can still
have a cold start when its tools or prompt change.
The recovery task used a simulated test command and separate hidden examples.
The other edit tasks had no shell access. These results cover small synthetic
Python repairs and one read-only diagnosis.

**Shorter prompt.** One extra six-task batch repeated round 1 with focused
previews and `--short-prompt`. Both runs solved all six tasks, including
the expected failure and successful rerun. Processed prompt tokens fell
from 10,478 to 10,167, but generated tokens rose from 2,436 to 2,593.
Model requests rose from 24 to 27 and tool calls from 30 to 33. Time per
solve changed from 66.62 to 66.37 seconds. Keep the existing chat guidance.
This single comparison gives little evidence of a speed benefit.

## What the evidence suggests

Two recent preprints found different effects from changing harnesses.
[Pairing Matters](https://arxiv.org/abs/2610.32131) ran six harnesses with
three self-hosted models on the same 100 SWE-bench Verified problems.
Resolution varied by up to 44 percentage points for a fixed model, and the
best harness depended on the model. [HarnessTax](https://arxiv.org/abs/2612.05657)
found few significant success differences among three production harnesses
but substantial differences in cost from tool definitions, history and extra
model calls. Neither study tested Drove. Compare variants on each target
model and count the cost of failed attempts.

Drove already [batches independent reads, detects repetition and lets the
model retrieve captured output](../commands/chat-tools.md#inspect-tool-output).
It [masks older results before summarizing](../commands/chat-controls.md#automatic-compaction).
This order also performed well under tight windows in
[An Empirical Study of Harness Design](https://arxiv.org/abs/2609.20804).
Keep these as the baseline.

## 1. Keep failed tests visible through the end of a turn

I simulated three approved operations through
[`TurnVerification.execute`](../../src/drove/verification.py) on a valid
Python file. An edit set the outcome to `unverified`, a failed `pytest -q`
set it to `failed`, then a successful `ruff check .` set it to `passed`.
The final reminder was empty. The baseline recorded only the latest check.
The failed result remains in history, but the final status can mislead
someone checking whether the tests passed.

Keep a per-turn record keyed by command and resolved working directory.
Track which version of the edits each check followed. A successful rerun of
the same check can clear its failure. An unrelated check cannot. After a
new edit, show earlier results as stale. Preserve the existing single
reminder and include unresolved checks in the final status even if shell
access is unavailable. Reuse existing tool references to avoid copying
sensitive commands into telemetry.

Cover both orderings of a failing test and a passing lint check, a successful
retry, the same command in another directory, a timeout and an edit after a pass.
A denial supplies no test result. Never grant a command or rerun it
automatically. [Done, But Still Working](https://arxiv.org/abs/2611.22901)
found that stopping after two passes on an unchanged patch cut costs, but
the study could not rule out a loss of quality. Keep independent grading.

## 2. Return a complete function when the model finds its definition

[`read_file`](../../src/drove/tools.py) defaults to 200 lines.
[Large results](../../src/drove/tool_output.py) turn into a preview of the
first and last 512 characters once they exceed 4,096 characters. A model
can locate a function precisely and still miss its body.

I tried each read strategy at the definition line of every Python function
under `src/drove`, including methods, nested functions and async functions.
The table counts functions whose entire numbered source appeared contiguously
in the first response, and sums characters across all 1,967 reads per row.

| Range starting at the definition | Complete functions | Characters sent |
| --- | ---: | ---: |
| Default, up to 200 lines | 1,173 (59.6%) | 2,589,838 |
| Up to 24 lines | 1,567 (79.7%) | 2,229,572 |
| Up to 40 lines | 1,776 (90.3%) | 3,558,875 |
| Up to 60 lines | 1,868 (95.0%) | 5,161,790 |
| Through the function's last line | 1,910 (97.1%) | 1,569,905 |

The last row used Python's syntax tree to supply the correct end line.
It saved 39.4% of result characters. This excludes decorators, callers,
search results, parsing time and subsequent requests. Short functions count
as often as long ones. Real tasks may need the surrounding code. A fixed
40-line limit missed every function longer than 40 lines.

<details>
<summary>Reproduce the read comparison from the baseline checkout</summary>

Run this with the project's Python environment at the repository root.
It reads tracked files and calls no model.

```python
import ast
import json
import subprocess
from pathlib import Path

from drove.tool_output import preview_output
from drove.tools import ToolContext, ToolFailure, execute_tool

paths = subprocess.check_output(["git", "ls-files", "src/drove/*.py"], text=True).splitlines()
context = ToolContext(read_roots=(Path.cwd(),))
for limit in (None, 24, 40, 60, "function"):
    total = complete = chars = 0
    for path in paths:
        source = Path(path).read_text()
        lines = source.splitlines()
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            start, end = node.lineno, node.end_lineno
            args = {"path": path, "start_line": start}
            if limit == "function":
                args["end_line"] = end
            elif limit:
                args["limit"] = limit
            result = execute_tool("read_file", json.dumps(args), context=context)
            assert not isinstance(result, ToolFailure)
            sent = preview_output(result)
            expected = [f"{i}| {lines[i - 1]}" for i in range(start, end + 1)]
            offset = int(sent != result)  # Skip the preview header.
            complete += sent.splitlines()[offset:offset + len(expected)] == expected
            total += 1
            chars += len(sent)
    print(limit, total, complete, chars)
```

</details>

**Experiment.** When `search_files` matches a Python definition, append
its inclusive line range to the hit so the model can use the existing
`start_line` and `end_line` arguments. Parse only bounded, already approved
files with matching lines. Fall back to today's text result for invalid,
oversized or unsupported input. Keep normal read approvals and stale-file
checks. Compare with a cheap alternative that suggests a short initial
range in the tool description. Measure how often models use the range,
follow-up reads, time to first correct edit and total task time.

Avoid injecting a repository map into every request. [How Should Agents See
Code?](https://arxiv.org/abs/2611.07286) found the most benefit when locating
code was the hard part. [Analyzing and Mitigating Cost-Inefficient
Behaviors](https://arxiv.org/abs/2609.30725) found that adding structured
retrieval sometimes increased cost. Include tasks where the model already
knows the path to expose that overhead.

## 3. Advertise only usable tools

A mocked HTTP request through [AgentLoop](../../src/drove/agent_loop.py)
and the [stream client](../../src/drove/tui/stream.py) with plan mode enabled
contained all 11 built-ins. Dispatch still blocks `write_file`, `edit_file`
and `shell_execute`. A fresh [headless chat](../commands/chat.md#headless-chat)
with no grants has even fewer usable tools.

| Tool definitions sent | Tools | JSON bytes | Reduction |
| --- | ---: | ---: | ---: |
| Baseline built-ins | 11 | 7,423 | — |
| Omit the three blocked in plan mode | 8 | 5,206 | 29.9% |
| Fresh local headless run without grants or automatic approvals | 6 | 4,450 | 40.1% |

These are alternative filters on `TOOL_DEFINITIONS`, serialized with
`json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()`.
The reductions apply only to the tool array. The chat template determines
the token count and cache reuse affects timing.

In the headless case, the [policy](../../src/drove/tool_policy.py) requires
approval for both edits, shell commands and URL fetches. No one can approve
them, and the fresh run has no background job to check. Omit those five
definitions. I checked representative calls against the policy, then
confirmed that accepting local edits and supplying matching command and
origin grants enabled them. Derive availability from the effective grants,
including command groups. Keep job status available where a job can exist.
When editing is unavailable, tell the model why so it can report the limit.

Share the filter across terminal chat, headless and ACP. Preserve explicit
tool subsets, plan-mode MCP restrictions, tool-free summaries and dispatch
checks. Keep ordering stable within a mode and restore editing tools when
leaving it. Test blocked calls from a simulated model even with the schemas
absent. Measure rendered prompt tokens, rejected calls and time to a correct
plan, including the first request after a mode switch.
[Codex's agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/)
illustrates why changing a prompt prefix can invalidate cache reuse.

## What to remove

### Remove duplicate work first

- **A second copy of the user's message in size estimates.** After a shared
  shell command, the TUI saves the original draft as `typed` for undo.
  [Streaming](../../src/drove/tui/stream.py) strips it, but
  [compaction](../../src/drove/compaction.py) has a second list of local
  fields that misses it. In a simulated conversation with a 600-character
  draft, the estimator counted 4,575 serialized characters. The messages
  sent measured 3,962 using the same serialization. That changed the
  25% test for whether a summary was worthwhile. Use one projection for
  requests and estimates. Test identical outgoing messages and preserve
  `typed` in saved sessions. The extra copy never reached the endpoint.
- **The checklist echoed after every successful update.** The model already
  supplies all items in `todo_write`. On a five-item example, keeping only
  the success line cut the result from 180 to 34 characters.
  [The plan reader](../../src/drove/sessions.py) reconstructed the same
  five items from the arguments in both cases. Shorten only the model-facing
  result when the arguments are visible. Keep full errors, saved output and
  the terminal view. Retain the checklist in summaries when arguments are
  clipped. Test resume, compaction, clearing the list and undo.
- **Two ways of teaching file ranges.** Advertise one-based `start_line`
  and `end_line` and update the continuation hint to match. Hiding
  `offset` and `limit` and their cross-references saved 232 bytes across
  the built-ins. Keep accepting both formats for older prompts and calls.
  Check off-by-one errors and continuation across long files before rollout.

### Test before hiding a feature

| Candidate | Experiment | Reason to keep it |
| --- | --- | --- |
| `explore_codebase` | Compare direct reads against delegation on known-file edits and broad questions separately. Count child calls. | The [child](../../src/drove/agent_loop.py) can spend eight tool-enabled steps plus a final answer, but isolates broad searches from the main context. |
| Full MCP catalog on each ACP request | Try a stable subset chosen per session for large catalogs. Measure missed tools, extra discovery calls and cache misses. | [ACP](../../src/drove/acp_mcp.py) users may need specialized tools. Small catalogs may cost less to send in full. |
| Repeated built-in guidance | Shorten the 1,844-character [coding guidelines](../../src/drove/project_context.py) where tool descriptions already explain arguments. Compare invalid calls and verification rates. | Smaller models may need examples. Preserve safety, verification and all user-approved instructions. |

[Anthropic's tool discovery experiments](https://www.anthropic.com/research/advanced-tool-use)
support deferring large catalogs. That does not establish a benefit for
eleven local tools. [Evaluating AGENTS.md](https://arxiv.org/abs/2602.11988)
found extra instruction files could increase work. Its results motivate
testing shorter defaults, with project instructions held fixed.

### Keep the protections and skip speculative additions

Keep `read_tool_output` because it can recover diagnostics without rerunning
a command. Keep both loop checks. [ToolLoopGuard](../../src/drove/tools.py)
catches identical failures and repeated calls, while
[TurnProgress](../../src/drove/progress.py) detects unchanged reads spread
across a turn. Keep approvals, stale-file checks, snapshots and overflow
recovery. Defer a permanent reviewer, automatic retries after successful
checks and a repository-wide index until a measured failure justifies them.

## How to decide what ships

Extend [bench_chat.py](../../scripts/bench_chat.py) and
[score_chat.py](../../scripts/score_chat.py) before comparing defaults.
The two built-in checks compare syntax trees. The snapshot runner advertises
seven tools and gives no shell approval. It cannot by itself exercise the
plan-mode change or a test-and-fix cycle.

- Keep the existing fixtures as smoke tests. Add plan tasks with known file
  and symbol targets, edits in long files and multi-file repairs with hidden
  regression tests. Use scripted tool outcomes for verification edge cases.
  Run live test-and-fix tasks only in isolated disposable environments with
  a fixed set of approved checks. Grade the resulting patches independently.
- Compare each change separately on the same tasks, hardware, quantization,
  context limit, sampling settings and time budget. Compare the default
  Qwen3-8B with a larger coding model. Run three paired repetitions as a
  pilot, alternate order and separate cold starts from warm sessions. Use
  fresh workspaces and isolate caches across variants. Repeat on held-out
  tasks and report paired uncertainty by task before changing defaults.
- Report solved fraction, **total elapsed seconds across all attempts divided
  by solves**, median and p95 latency, model calls, processed and cached prompt
  tokens, generated tokens and tool failures. Include timeouts and failed
  attempts. Report zero solves explicitly. Keep missing backend timings
  unknown. Count summary and child requests once. Separate infrastructure
  errors from incorrect patches.
- Require the verification cases to pass and permission behavior to stay
  intact. For speed changes, require lower time per solve and evidence that
  solve rate stays within an agreed regression margin. If results vary by
  model, keep the optimization opt-in for that model.

## Follow-up experiments

**Cache reuse.** [Drove's compaction policy](../../src/drove/compaction.py)
requires reclaiming 15% of the window to mask before the summary threshold.
Use the [recorded timings](../commands/chat-tools.md#tool-progress-and-recovery)
to measure extra prompt processing after each mask before adjusting that
threshold. Preserve overflow recovery. [Context Has a Price](https://arxiv.org/abs/2611.22238)
found the cost effect could reverse under prefix caching. Local elapsed time
needs separate measurement. The [runtime benchmark](../commands/tune.md#benchmark-a-gguf-model)
disables prompt caching.

**Targeted review.** For difficult patches, compare one independent,
read-only review of the request, diff and unresolved checks against spending
the same time on the original agent. [Rethinking Verification](https://arxiv.org/abs/2610.34577)
found benefits from independent critics on frontier models, while
[HarnessTax](https://arxiv.org/abs/2612.05657) found that enabling general
subagents in one Codex experiment tripled cost without improving success.
Keep review optional until it catches enough regressions on local models to
justify the extra generation.
