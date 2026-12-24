# Architecture and trust boundaries

The portable project separates **what is evaluated** from **how a model is served**. Historical local scripts and model artifacts are not the public API.

## Data flow

```text
frozen fixture → evaluator / incident state machine → model-neutral request
                                                    ↓ ask(request)
                                               inference adapter
                                                    ↓
                                            external local worker
                                                    ↓ response
numeric report ← grader / isolated code judge ← evaluator
```

`src/localbench/evals/` owns fixture integrity, task selection, budgets, completion status, task grading and the simulated incident state. `src/localbench/inferences/` owns transport and model-specific execution. The seam is a JSON-serializable request/response exchange, exposed to the evaluator as `ask(request)`. The evaluator must not know which process, HTTP service, tokenizer or model runtime produces the answer.

The request carries a task identifier, prompt, output limit and seed. Runtime adapters normalize the response needed for scoring and timing. Generated text is data, not a command for the transport to execute. Gold answers and hidden cases belong to the evaluator, not the inference request. Model-specific token boundaries must be normalized before the evaluator computes final-answer status; they are not a reason to duplicate grading inside each adapter.

## Module responsibilities

| Area | Responsibility | Must not own |
|---|---|---|
| `src/localbench/evals/suites.py` and `src/localbench/evals/data/` | Frozen fixture loading and integrity | Model files, runtime process control |
| `src/localbench/evals/agent.py` | Evaluation turns, budgets and mock incident actions | Host shell tools or backend lifecycle |
| `src/localbench/evals/grading.py` and `src/localbench/evals/judge.py` | Exact/tolerance checks and constrained code tests | Serving setup or model weights |
| `src/localbench/inferences/transport.py` | Fixed inference exchange | Reference answers or grader selection |
| `src/localbench/inferences/inkling/` | Optional MLX worker and single-stream expert-cache experiments | General multi-request scheduling guarantees |
| `src/localbench/cli.py` and `src/localbench/runtime.py` | Trusted orchestration, worker lifecycle and sandbox invocation | Alternative grading logic |
| `src/localbench/telemetry.py` | Numeric sampled process-tree RSS and Darwin system swap, with explicit unavailable capabilities | Per-request attribution or unique physical-memory claims |
| `src/localbench/report.py` | Sandboxed aggregation and completeness/safety checks | Model lifecycle or inferred missing results |
| `configs/` and `scripts/` | Explicit setup/run configuration | Downloaded model payloads or personal runtime paths |
| `results/` | Sanitized historical numeric evidence | Prompts, responses, traces or tracking endpoints |

Inference lifecycle code owns starting, waiting for and stopping its processes; it must not become a second evaluator. Scoring owns budgets and statuses, not service readiness. Keep these ownership rules even if command-line orchestration wires both together.

## Safety boundary

Evaluation and aggregation run under Sandbox Runtime (SRT), with no network and narrowly allowed filesystem writes. Trusted local inference transport may run outside that sandbox to reach the local model process; it must expose only a fixed inference protocol, never arbitrary model-selected operations. Fixture generation, grading and analysis are not reasons to bypass SRT.

The Python judge applies AST restrictions, isolated subprocess execution and time/resource checks. It supports a constrained Python subset; it is **not a standalone security boundary for arbitrary hostile code**. Mock incident actions only mutate a simulated graph and never operate on real services. Review effective sandbox settings and the judge implementation before running untrusted evaluation output.

## Deliberate limits

- The Inkling worker rejects encoded inputs over 4096 tokens. Historical larger serving-context flags do not expand the evaluated contract.
- Pipeline V2 overlaps work for a single token stream. It does not establish safe concurrent model calls or cancellation behavior.
- A transport timeout is not evidence that remote inference was cancelled. End-to-end cancellation propagation, orphan cleanup and shutdown under every failure need explicit tests.
- Portable telemetry deliberately does not reproduce the historical optional GPU, CPU, thermal or disk counters. Profile safety checks fail closed when RSS or system-swap evidence is missing.
- RSS, allocator peaks, system counters and inference timings have distinct scopes. They cannot be silently substituted for one another in a normalized score.
- Optional MLX/Muse/model setup is separate from the dependency-light offline fixture and grading path. No model weights or inference environment are needed to inspect checked-in numeric results.

See `docs/experiments.md` for historical evidence and `docs/reproducibility.md` for the reproduction boundary.

## Adding a level

Add a new immutable `levelNN.jsonl` fixture and SHA-256 entry to
`src/localbench/evals/data/manifest.json`, with its source/protocol provenance.
The registry is the source of truth; CLI level names are not duplicated in a
second hard-coded list. Preserve old fixtures, declare score/calibration splits,
check unique task IDs and disjoint splits, and add oracle/negative-answer tests.
Reuse existing grader categories where their semantics actually match; add a
new grader with tests when they do not. Do not import a model backend to define
a task. The fixed ten-case concurrency screen remains pinned to level02
calibration so future levels do not silently change historical profiling work.
