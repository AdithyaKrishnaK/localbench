# Historical experiments and their limits

These are local pilot observations, not leaderboard results or a portable performance guarantee. No new inference was run to prepare this repository. Numeric exports live in `results/`; their source SHA-256 hashes and byte counts are in `results/provenance.json`. Raw prompts, responses, private traces and tracking addresses are excluded from the exports.

## Decision rule

Compare paired task accuracy first. An accuracy-difference interval containing zero is inconclusive. Report completion budgets, failures, latency and memory separately rather than selecting a winner by token throughput. A task-bootstrap interval measures variation over these tasks, **not** repeated-run timing uncertainty or generalization to other models and machines. There is one measured run per configuration; level01 has three passes inside its one run. No timing noise floor or causal bottleneck has been established by these artifacts.

## Level 01: exploratory baseline

20 fixed tasks, three consecutive greedy passes of Inkling Mini Pipeline V2. All three passes produced the same token sequences for every task: this is determinism evidence, not 60 independent task samples. Each pass scored 19/20; the combined 57/60 is 95%, with a task-cluster bootstrap 95% interval of 85–100%. No responses hit the cap. Decode was 12.94 tokens/s [12.66, 13.19], and total per-request inference time was 1479.94 seconds. Per-pass decode was 13.25, 12.46 and 13.13 tokens/s.

The 10,000-resample percentile bootstrap retains all three attempts for a task together. The task suite mixes simple knowledge, logic, math, code, formatting, mock tool serialization and synthetic retrieval. Formatting checks can verify structure without meaning. A concurrent download could affect timing. This exploratory suite must not be compared directly with level02 accuracy.

## Level 02: frozen hard pilot

40 scored tasks, one pass per configuration, temperature 0.3 and deterministic positive per-task/turn seeds. Seed equality does not imply matching random streams between engines. Standalone answers have a 2048-new-token cap. Incident agents have up to 13 turns of 384 tokens each, plus a 20-minute check at turn boundaries. Capped, invalid, wrong, resource-limited and turn-exhausted attempts count as failures.

| Configuration | Correct | Attempts | Accuracy (%) | Accuracy 95% low (%) | Accuracy 95% high (%) | Decode (tokens/s) | Inference time (s) | Truncated | Tool errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inkling Mini Pipeline V2 (`v2`) | 24 | 40 | 60 | 45 | 75 | 13.82 | 4417.25 | 13 | 9 |
| Glimmer Metal INT4 (`off`) | 32 | 40 | 80 | 67.5 | 92.5 | 13.27 | 2672.40 | 5 | 0 |
| Glimmer Metal INT4 + DFlash (`on`) | 35 | 40 | 87.5 | 77.5 | 97.5 | 28.69 | 1423.05 | 4 | 0 |

The final DFlash score is **35/40**, not an intermediate partial run. Its remaining failure is invalid; the other four failures are truncations. All three configurations have zero unmeasured decode turns in these score exports. Decode 95% task-bootstrap intervals are V2 [13.34, 14.33], off [12.82, 13.68], on [26.77, 30.65] tokens/s. These are task-composition intervals, not repeated-speed confidence intervals.

| Paired comparison | Difference (percentage points) | 95% low (percentage points) | 95% high (percentage points) |
|---|---:|---:|---:|
| off minus V2 | 20 | 7.5 | 32.5 |
| on minus V2 | 27.5 | 15 | 42.5 |
| on minus off | 7.5 | -7.5 | 22.5 |

The paired accuracy interval for DFlash versus off includes zero: **an accuracy improvement is not established**. The report uses 10,000 paired task resamples, retaining repeats together when present. One scored task changes accuracy by 2.5 percentage points. Category counts are too small for reliable category rankings.

The suite covers science, mathematics, coding, debugging, logic, instructions, simulated incident handling, synthetic retrieval and constrained placement. The public AIME 2024 subset can be training-contaminated. Other tasks are original/template-based, not official GPQA, LiveCodeBench or BFCL tests. Template correlation is not captured in the intervals. Fixture provenance and source rights are described in `THIRD_PARTY.md`; checking in a snapshot does not grant rights beyond its source terms.

## Concurrency profiling: separate workload, not another scored benchmark

Ten non-agent calibration tasks, 512-token cap, one identical unmeasured warmup per configuration, prefix cache disabled. There is **one run per cell**, no repeated-run spread and no speed confidence interval. Correct/truncated counts diagnose whether comparable work completed; they are not level02 accuracy estimates. The generated token counts vary between runs, so even aggregate throughput is not a fixed-work comparison.

| Configuration | Concurrency | Wall (s) | Aggregate (tokens/s) | Median request (s) | Median TTFT (s) | Sampled tree RSS peak (GB) | Correct | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 1 | 231.87 | 11.74 | 20.74 | 1.92 | 14.77 | 9 | 1 |
| off | 2 | 160.31 | 16.99 | 27.17 | 2.43 | 15.63 | 9 | 1 |
| off | 3 | 132.09 | 20.82 | 32.42 | 2.80 | 15.68 | 9 | 1 |
| off | 4 | 129.02 | 21.89 | 43.52 | 4.32 | 15.68 | 9 | 1 |
| on | 1 | 131.24 | 22.10 | 10.10 | 2.61 | 19.09 | 8 | 2 |
| on | 2 | 103.29 | 27.17 | 15.43 | 2.77 | 19.09 | 9 | 1 |
| on | 3 | 127.02 | 22.58 | 29.97 | 3.75 | 19.02 | 9 | 1 |
| on | 4 | 113.30 | 24.15 | 38.33 | 5.39 | 19.14 | 9 | 1 |

All eight final cells contain ten transport results and zero transport errors; sampled system swap growth is zero in every cell. System swap growth is not per-process memory attribution and does not imply the system had no pre-existing swap. Failed-start artifacts are not substituted for final completed runs.

**Power confound:** off/1 contains 2 battery samples out of 234; on/3 contains 56/129; on/4 is entirely on battery (116/116). The other final cells were sampled on AC. This invalidates a clean causal comparison of concurrency settings, especially on/2 versus on/3–4. The on/2 aggregate rate is the largest observed cell, not a proven optimal concurrency. Throughput flattens while median latency rises, but these counters do not identify a limiting subsystem; do not attribute it to bandwidth, GPU saturation or DFlash scheduling without a controlled profile.

## Measurement boundaries and non-claims

- Inference time sums request timings; it excludes startup, grading and orchestration. Concurrency wall time includes the dispatch loop and request subprocess overhead but excludes warmup/startup. Neither is user-visible end-to-end deployment cost.
- Decode excludes each request's first token. Tokenizers, chat wrapping, low-reasoning settings, engine implementations and timing boundaries differ. Cross-model tokens/s is not equal-work throughput.
- Historical Muse process-tree footprint readings were implausibly small relative to observed RSS/model residency. They are excluded from the score comparison and from derived accuracy-per-GB claims. Sampled process-tree RSS is more useful here, but it can double-count shared pages, misses between-sample peaks, and is not unique physical memory. MLX allocator peaks measure something else again.
- Disk-read counters and system GPU, thermal and swap telemetry include other activity; no energy claim or per-request hardware attribution is made.
- These tasks do not establish arbitrary repository maintenance, safe arbitrary shell execution, open-ended architecture judgment, long-context quality or broad model capability.
- The worker enforces a 4096-token encoded input bound. Serving context settings are not evidence of evaluated longer inputs. Pipeline V2 is a single-stream experiment, not proven multi-request serving. Cancellation propagation and cleanup under all failures remain unproven.
- A stronger follow-up would predeclare the accuracy decision threshold and timing noise floor, run randomized repeated AC-only configurations on identical fixed work, capture limiter counters, and report spread before claiming speedups.
