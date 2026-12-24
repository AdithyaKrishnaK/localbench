# Four-point latency / memory / accuracy frontier

The published comparison uses **existing completed Level 02 runs only**:
Inkling V2, Neutrino-2, Glimmer regular, and Glimmer DFlash. All have 40 tasks,
one scored pass, and concurrency 1. No new Muse inference is required.
The proposed three-pass/concurrency-3 scored experiment is excluded: no scored
results were produced.

## Artifacts

- `results/frontier/accuracy-bubbles.svg`: p95 latency versus RSS; bubble area
  proportional to accuracy, horizontal 95% latency intervals.

- `results/frontier/frontier.json`: full precision, confidence intervals, method,
  limitations, and SHA-256 hashes/byte counts of local source artifacts.
- `results/frontier/frontier.csv`: four numeric operating-point summaries.
- `results/frontier/accuracy-latency.svg`: accuracy versus p95 latency.
- `results/frontier/memory-latency.svg`: sampled RSS versus p95 latency.

Graphs render directly in the README on GitHub; no HTML viewer needed.

All four points are nondominated on the measured point estimates. Lower latency
and RSS trade against higher accuracy. This does not establish statistical
dominance or a model-intrinsic ranking.

## Methods

- **Accuracy:** correct / 40; wrong, invalid, truncated, and exhausted attempts
  remain failures. Source rows must match all 40 frozen IDs, trial 0, and the
  fixture digest. Stored correctness must agree with the status.
- **Latency:** sum of request elapsed across each whole task/incident, checked
  against its recorded inference seconds. All outcomes retained. Excludes
  grading/startup; backend timing and queue boundaries may differ. p50 uses
  arithmetic median; p95 uses nearest rank.
- **95% intervals:** 10,000 task-ID bootstrap samples, seed 128, percentile
  indices 249 and 9749. Single pass per point, no independent-repeat uncertainty.
- **Memory:** peak sampled process-tree RSS from each run's common telemetry
  stream, decimal GB. Not footprint, MLX allocation, unique physical memory, or
  a hard maximum. No RAM CI. Independent concurrent safety-gate counters are
  not mixed into this basis.
- **Pareto:** maximize accuracy, minimize p95 latency and RSS. Dominance requires
  no worse on all three and strictly better on at least one. Projections alone
  do not determine three-axis dominance.

Power and machine activity differ; Neutrino overlapped CPU maintenance tests.
Engines, tokenizers, caches, reasoning, and sampling also differ. Task-template
dependence and training contamination are not removed by bootstrap intervals.
Neutrino medium reasoning stays within 2048 total standalone tokens / 384 per
incident turn, unlike its vendor's 30000-token thinking benchmark.

## Regenerate without inference

From the source checkout, with SRT and the original ignored archives present:

```sh
.venv/bin/python scripts/existing_frontier.py runs/frontier-regenerated
```

The output directory must be fresh. The host only creates it and launches SRT;
reading, validation, aggregation, bootstrap, and rendering happen inside SRT.
No candidate code or model inference is executed.

The original archives stay local. Publish only the numeric JSON/CSV and standalone SVG graphs; launcher-generated `sandbox.json` contains local paths.
`scripts/frontier.py` is the separate exporter implemented for a prospective
three-pass/concurrency-3 protocol; it is not the source of this published result.
