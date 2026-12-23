# Fewer round trips to a verified result

[Design proposals](./README.md) · [Coding harness](../harness.md)

## Progress

- [x] Replay recent sessions and separate recurring delays from historical outliers.
- [x] Measure time and tokens per verified success in the existing benchmark.
- [x] Let background jobs wake the agent and make terminal outcomes explicit.
- [x] Give the model short, recoverable shell results.
- [x] Detect stalled work across tools and prompt the model to finish verified tasks.
- [ ] Complete paired trials and review failures before changing defaults.

The [three experiments](../cli.md#harness-experiments) are independently
opt-in. The [coding benchmark](../cli.md#coding-benchmark) can run each against
the default settings with matching seeds. The log tests cover both a visible
tail and a hidden middle line that requires a retrieval.

Start with waiting. A model that guesses when a command will finish can spend
minutes asleep, then spend more requests checking a job that has already ended.
Drove knows when its own jobs exit. Use that information before changing model
settings or reducing the context window.

## Evidence

The sample covers all five saved sessions started on December 22–23, 2026
with tool calls, through the last save at 21:25 UTC on December 23. All used
the same model. Six tool-using sessions from December 20–21 serve as historical
examples. They span different workloads and harness revisions. Session files
do not establish the running revision or whether the user achieved their goal.

| Recent observation | Implication |
| --- | --- |
| 341 of 462 calls used the shell. 354 of 404 tool-calling replies requested just one tool. A single user turn accounted for 161 of the 404 replies. | A saved round trip avoids sending the growing conversation again. Measure requests as well as calls. |
| 32 completed foreground commands began with a fixed sleep of 60–290 seconds. They requested 6,310 seconds, about 53% of summed tool duration. One session accounted for 80% of that waiting. | Start with jobs whose completion Drove can observe. Some waits covered real external work. Summed durations can overlap. |
| Six sleeps totaling 780 seconds were each followed immediately by a check of a job with a 30-second deadline. Across the recent five sessions, five distinct jobs generated 16 timeout reports, including 11 repeats. | The lookup succeeded for all 16 timeout reports. The underlying job timed out. Preserve both facts. |
| 420 of 422 main requests reported 14,291,334 prompt tokens and 92,636 generated tokens in total. | Prompt usage includes reused context. Cache misses, elapsed time and task success need separate measurements. Summaries and child requests can add uncounted work. |
| Three verification reminders were followed by 13 assistant replies and 10 tool calls. The current command matcher recognized no checks across the sample. | These included non-coding tasks. Distinguish an unavailable check, an inconclusive command and a verified result. |

We reconstructed archived turns with [full_conversation](../../src/drove/session_export.py),
excluded restatements, paired calls with their own results and cross-checked all
3,008 calls against [session_tool_stats](../../src/drove/sessions.py). No saved
commands were executed. [Read replay](../../scripts/replay_progress.py) found
zero unchanged reads in the recent five. An older 1,321-call session had 463
and would reach the current detector's first checkpoint at call 228. Another
943-call session had just one. Length alone is a poor reason to stop.

## 1. Establish a success baseline

Extend [bench_chat.py](../../scripts/bench_chat.py) with deterministic jobs,
shell responses and a fake clock. Keep existing code fixtures isolated from
real shell access. Include a short fix, a slow build, a timeout, a large log
with a decisive middle line, an alternating failure loop and a long task with
genuine progress. Give each a hidden check of the final state or answer.

Meter each stream once, including final answers, retries, summaries and
exploration. Track time to first verified result, time to final answer, calls
after verification, prompt and generated tokens, and usage coverage. Separate
waiting for approvals, tools and model replies. Record cached tokens when
available. In the only recent session with per-reply timings, five replies
took over 90 seconds each. Service logs show two backend starts of about 91
seconds each. They cannot explain every slow reply. Report cold and warm runs
separately and record time to first token before tuning model residency.

**Acceptance.** A false claim, premature pause or benchmark timeout cannot
pass. A fixture with a child request and a summary reconciles with the stream
totals. Missing usage stays unknown. Divide time and tokens across all
attempts by the number of verified solves. Report zero solves explicitly.

## 2. Wait on the job

In [tools.py](../../src/drove/tools.py), show the effective deadline at launch.
Add an optional bounded wait to `check_background_task`, keeping an immediate
check as the default. Wake on completion, cancellation or the wait deadline.
Release the task lock before waiting. A wait expiring leaves the job running.
Keep ownership, process limits, command approvals and the 30-second default
execution timeout intact.

Tell the model to set an appropriate timeout for long commands, use managed
jobs when independent work exists, and wait directly when blocked. While a
job runs, group independent reads using the existing parallel read support.
Keep shell and edit ordering intact. Surface terminal status, exit code and
diagnostic tail once. A repeated check can refer to the visible result and
explain that waiting cannot change it.
Never silently rewrite a shell command or assume an external process ended.

**Acceptance.** A two-second fake build wakes a 60-second waiter in two
seconds with one tool response. A timed-out job has one terminal report and
no repeat polls in the scripted task. Test cancellation, expired IDs, owner
isolation and a running job whose output changes. In paired runs count fixed
sleeps, unmanaged launches and repeat polls to catch work moving outside Drove.

## 3. Shorten new shell results

An offline trial of the existing [head-and-tail cap](../../src/drove/tool_policy.py)
at 2 KiB on successful shell results affected 36 calls and removed 102,555
of 426,891 tool-result bytes (24%). This is a payload experiment. Token and
latency savings depend on cache reuse and how often the model needs more detail.

Apply the preview on first send in [compaction.py](../../src/drove/compaction.py).
Preserve exit status, warnings, diagnostic tails and the existing capped
transcript. Provide a bounded, session-scoped way to retrieve omitted lines
without re-executing the command. Keep failures intact. Use the same tail
preservation for summaries. Leave earlier prompt prefixes and automatic
masking thresholds stable.

**Acceptance.** Recover a decisive middle line without rerunning the job.
Check multibyte output, repeated call IDs, compaction, resume and export.
Count all retrieval turns in the comparison. Reject a smaller preview if
it increases total cost per solve.

## 4. Recover from stalls and finish

The [existing guard](../../src/drove/tools.py) can block identical consecutive
shell probes. An intervening call breaks the streak, and a blocked call still
leaves the model free to try again. Extend [TurnProgress](../../src/drove/progress.py)
in the [shared loop](../../src/drove/agent_loop.py). Start in replay only. Track
repeated terminal job IDs, repeated denials and alternating call signatures
with unchanged outcomes. Distinguish changing output, active jobs and new
evidence. Retain the signals across compaction and reset at a new user turn.

Trial a checkpoint after two recurrences of the same unsuccessful pattern
within eight tool-calling replies. At 32 replies, also check whether there is
an unmet goal and any new evidence. This review would touch 3 of 19 recent
tool-using turns. Attach one brief recovery hint to the next result. Ask for
the missing fact, a different action or a precise blocker. Pause only if
the same stall persists through recovery. Never end a turn on length alone.

Use [verification.py](../../src/drove/verification.py) to surface check status
with the relevant result. Prefer a focused direct check before drafting the
answer. If it passes and all requested outcomes are covered, finish. If
verification is unavailable, state the gap once. Test a non-code task with
an explicit check of the requested state. A successful pipeline, status
lookup or whitespace check cannot establish a full task pass.

**Acceptance.** An alternating loop changes course or pauses after one failed
recovery. A changing build, a new edit followed by a retest and a productive
long task continue. A verified short fix ends without another exploratory
call. Exercise interactive, headless and ACP behavior.

## Rollout

### Initial checks on December 23

A later snapshot at 21:57 UTC included 12 sessions with 3,142 calls and no
missing results. Offline recovery replay suggested three hints and no pauses.
Across the six sessions started on December 22–23, previewing each tool result
once reduced the combined text from 566,203 to 431,247 bytes. A middle section
of each of the 54 shortened results matched its original. These figures
exclude the tool schema, repeated prompt history and any retrieval requests.
Only paired model runs can measure the effect on tokens per solve.

In a small `slow-build` pilot, two complete pairs ran without other requests
on the local server (warm model, seeds 42 and 43). Both variants solved both
tasks. Managed waiting used six model requests in total versus ten at baseline,
with 6,159 versus 10,342 prompt tokens per solve. Median wall time fell from
7.58 to 4.48 seconds. Including the fixture's simulated waits gave medians
of 20.08 seconds at baseline and 6.48 with managed waiting. Excluding one
pair with competing traffic and one incomplete pair left too little evidence
to change the defaults. The other scenarios still need paired model trials.

### Criteria for changing defaults

Compare each change independently against the same baseline. Pair at least
five runs per fixture with the same model, context, sampling, cache state
and budgets. Randomize order. Report raw solve counts, median and slowest
paired completion times, and tokens per solve. Inspect every lost solve,
premature pause and unsupported success claim before enabling a change.

Proposed targets are 20% lower median time on waiting tasks and 15% fewer
prompt tokens per verified solve on verbose tasks, with no lost solves or
new false completions. Repeat borderline results. Keep each change reversible
and leave it disabled if the gain disappears once retries are counted.
