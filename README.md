# LocalBench

A local model evaluation lab comparing **correctness, task latency, throughput,
and memory**. Developed on a **48 GB Apple M3 Max**. Evaluation and analysis run
under Sandbox Runtime (SRT); hardware-specific inference runs separately.

This repository contains the benchmark, inference adapters, experiment methods,
and sanitized results—not model weights, vendor environments, raw responses,
private traces, or credentials.

## Repository contents

| Path | Contents |
|---|---|
| `src/localbench/evals/` | Frozen task sets, deterministic graders, simulated incidents, sandboxed evaluation loop |
| `src/localbench/inferences/` | Inference protocol, transport, and single-stream Inkling worker |
| `src/localbench/runtime.py` | Trusted backend lifecycle and fail-closed SRT launcher |
| `src/localbench/eval_concurrency.py` | Shared-server concurrent scored evaluation; no separate model copy per task |
| `configs/` | Glimmer regular/DFlash, Inkling, and Fermion/Neutrino examples |
| `scripts/` | Setup, pinned Glimmer download, tests, smoke test, and result analysis |
| `tests/` | Model-free unit and integration fixtures |
| `results/` | Sanitized numeric summaries and source hashes |
| `results/frontier/` | Four-model accuracy/latency/RSS comparison: JSON, CSV, SVG graphs |
| `docs/` | Architecture, detailed experiments, setup, methodology, and reviews |

Inference does not import answers or graders. Task generation, grading, agent
loops, and analysis stay inside SRT. Trusted model workers and fixed localhost
transport remain outside because Metal inference is unavailable inside SRT.

## Benchmark protocol

| Level | Distinct scored tasks | Calibration tasks | Purpose |
|---|---:|---:|---|
| 01 | 20 | 0 | Exploratory regression and greedy stability screen |
| 02 | 40 | 12 | Engineering, reasoning, coding, and simulated tool use |

Levels are versioned task sets, not calibrated difficulty scales or official
leaderboard scores. Add a level rather than changing tasks after observing
performance. Calibration and concurrency screens are not scored Level 02 runs.

**Level 02:** temperature 0.3; 2,048 total generated tokens per standalone task;
up to 13 incident turns of 384 tokens. Wrong, invalid, truncated, and
turn-exhausted attempts count as failures. Each completed scored configuration
below has **one pass, 40 tasks, concurrency 1**. Same requested seeds do not imply
identical sampling trajectories across engines or decoding modes.

## Completed Level 02 results

Latency is summed request elapsed per whole task/incident, including failures,
not total benchmark wall time. Memory is sampled inference process-tree RSS,
converted to decimal GB.

| Configuration | Correct (/40) | Accuracy (%) | Accuracy 95% CI (%) | Task p50 (s) | Task p95 (s) | Peak tree RSS (GB) |
|---|---:|---:|---|---:|---:|---:|
| Inkling-2-Mini, Pipeline V2 | 24 | 60.0 | 45.0–75.0 | 93.89 | 242.61 | 9.505 |
| Neutrino-2, speculative, medium reasoning | 13 | 32.5 | 17.5–47.5 | 17.19 | 54.56 | 5.515 |
| Glimmer INT4, regular | 32 | 80.0 | 67.5–92.5 | 44.88 | 160.51 | 14.949 |
| Glimmer INT4, DFlash | 35 | 87.5 | 77.5–97.5 | 26.87 | 71.94 | 18.356 |

Accuracy and latency intervals use 10,000 task-ID bootstrap samples. Full
precision, latency intervals, and source-artifact hashes are in
[`results/frontier/frontier.json`](results/frontier/frontier.json); tabular data
is in [`results/frontier/frontier.csv`](results/frontier/frontier.csv).

### Latency–memory–accuracy frontier

![Latency versus RAM: bubble area proportional to accuracy](results/frontier/accuracy-bubbles.svg)

**X:** p95 latency. **Y:** sampled process-tree RSS. **Bubble area:** accuracy.
Lower-left means lower latency and memory; larger bubbles mean higher accuracy.
Horizontal whiskers show 95% task-bootstrap latency intervals.

<details>
<summary>Additional projections and accuracy confidence intervals</summary>


![Accuracy versus task p95 latency, with 95% confidence intervals](results/frontier/accuracy-latency.svg)

![Sampled process-tree RSS versus task p95 latency](results/frontier/memory-latency.svg)

Graphs show two projections of the three-axis comparison. Whiskers are 95%
task-bootstrap intervals; RSS has no confidence interval.

</details>

Using **higher accuracy, lower p95 latency, and lower RSS**, all four measured
points are nondominated:

- **Neutrino:** lowest observed latency and RSS, lowest score.
- **Inkling V2:** higher score than Neutrino, lower RSS than either Glimmer mode.
- **Glimmer regular:** higher score and lower latency than Inkling, higher RSS.
- **Glimmer DFlash:** highest score, lower latency than regular, highest RSS.

This is an empirical point-estimate frontier, **not statistical dominance**.
DFlash's paired accuracy advantage over regular is **7.5 percentage points
[−7.5, 22.5]**, so an accuracy improvement is not established.

**Limits:** historical and new runs have different/mixed power and machine
activity; Neutrino overlapped maintenance CPU tests. RSS is not unique physical
memory, footprint, or MLX allocation; shared pages can double-count and sampling
can miss peaks. Backend timing boundaries, caches, tokenizers, reasoning
policies, and sampling differ. Single passes do not estimate run-to-run noise.
Neutrino's thinking is bounded within these token caps; this is not its vendor's
30,000-token-thinking-budget benchmark.

No new Muse inference is needed for this comparison. The proposed three-pass,
concurrency-3 scored Glimmer experiment did **not** produce scored results and
is excluded. See [frontier methodology](docs/frontier.md).

## Other completed experiments

### Level 01: Inkling stability

Inkling V2 scored **19/20 on each of three greedy passes**: 95% [85, 100].
Every task produced the same token sequence across passes. This is stability
evidence over 20 tasks, not 60 independent questions. Decode averaged **12.94
tok/s [12.66, 13.19]**. Do not compare this score directly with Level 02.

### Inkling single-stream optimization

Pipeline V2 uses a bounded expert cache, six fully resident expert layers, and
parallel known-route reads overlapped with GPU computation. It is **not
predictive prefetch** and is **not safe for concurrent requests**.

The five-task sustained screen measured **13.82 tok/s [12.95, 14.72]**, peak MLX
allocation **11.12 GB**, and sampled footprint **11.87 GB**. Longer prompts
reached **12.23 GB** footprint: a hard 12 GB ceiling was not established.
These are different memory measures from the Level 02 RSS table.

### Glimmer shared-weight concurrency screen

One Muse server, ten calibration cases per cell, 512-token cap, one excluded
warmup. One sweep only; no repeated-speed confidence intervals.

| Mode | Concurrency | Aggregate output (tok/s) | Batch elapsed (s) |
|---|---:|---:|---:|
| Regular | 1 | 11.74 | 231.9 |
| Regular | 2 | 16.99 | 160.3 |
| Regular | 3 | 20.82 | 132.1 |
| Regular | 4 | 21.89 | 129.0 |
| DFlash | 1 | 22.10 | 131.2 |
| DFlash | 2 | 27.17 | 103.3 |
| DFlash | 3 | 22.58 | 127.0 |
| DFlash | 4 | 24.15 | 113.3 |

DFlash concurrency 2 was best in this sweep. Aggregate rate already includes
concurrency; do not multiply it again. These cells are **not Level 02 scores**.

### Neutrino runtime calibration

A separate ten-case calibration scored **4/10**, with zero transport errors,
**61.59 end-to-end tok/s**, sampled peak tree RSS **5.231 GB**, and no observed
system-swap growth. Calibration is not the scored 40-task result above.
The completed scored run also had zero transport errors and no observed
system-swap growth. Its nonstreaming API does not provide authoritative TTFT;
native decode rates are not substituted for comparable task latency.

Historical details and paired comparisons: [experiment record](docs/experiments.md).

## Setup and usage

Run from the repository root. Python **3.12**, Node.js, and SRT are required.
Linux also needs SRT's platform sandbox dependencies.

```sh
git clone https://github.com/AdithyaKrishnaK/localbench.git
cd localbench
npm install -g @anthropic-ai/sandbox-runtime
bash scripts/setup.sh                 # CPU package; no model download
bash scripts/test.sh                  # model-free tests inside SRT
bash scripts/smoke.sh                 # canned-worker CLI/SRT integration
.venv/bin/localbench doctor
```

For optional Glimmer inference on supported Apple Silicon hardware:

```sh
bash scripts/setup.sh --muse          # separate pinned vendor environment
export LOCALBENCH_DATA="$HOME/.local/share/localbench"
bash scripts/download.sh             # ~16.24 GB pinned, SHA-256 verified export
.venv/bin/localbench doctor --config configs/glimmer.json
.venv/bin/localbench eval --config configs/glimmer.json \
  --level level02 --passes 1 --output runs/my-glimmer-run
.venv/bin/localbench report runs/my-glimmer-run
```

These are reproduction examples, not an active experiment queue. Use a **fresh
output directory** each time. Never run different model servers simultaneously.
Configurations specify trusted executables, model paths, and ports; `doctor`
checks prerequisites without loading weights.

Inkling requires an external compatible backend through `INKLING_PYTHON`, not
any arbitrary `mlx-vlm` release. Neutrino uses a separate Fermion environment
and `configs/fermion.json`; supply `FERMION_MODEL` and `FERMION_DRAFT` and review
upstream terms. The tested vendor runtime was `fermion-research==0.3.26`.
Existing LM Studio models and installed inference backends are not modified.

Regenerate the four-point report **without inference**, with the original local
run archives present:

```sh
.venv/bin/python scripts/existing_frontier.py runs/frontier-regenerated
```

Published summaries can be viewed without those archives. See
[reproducibility and setup](docs/reproducibility.md) for platform requirements
and backend details; [architecture](docs/architecture.md) describes boundaries.
Portability does not imply arbitrary hardware support: the tested Glimmer export
uses Apple Metal, and setup must fail rather than substitute models or engines.

## Security and provenance

Candidate Python is a restricted subset executed in resource-limited subprocesses
under SRT—not a general-purpose hostile-code service. Simulated tools cannot
access real infrastructure. Optional telemetry exports numeric measurements
only; prompts, responses, and traces remain local.

Do not commit checkpoints, environments, credentials, private model paths, or
sandbox policy files. Only the numeric summaries and standalone SVG graphs
are publication artifacts, not the whole local output directory.
See [third-party notices](THIRD_PARTY.md) and source hashes in the numeric exports.
