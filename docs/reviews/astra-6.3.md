# Architecture review — Astra 6.3

Reviewer: **GPT-6.3 Astra**, model ID `gpt-6.3-astra`, high reasoning.
Scope: portable source, tests, configuration and setup scripts; read-only static
review. The reviewer did not run inference or invent new performance results.

## Final verdict

**Publishable for the stated model-free, portable Mac evaluation scope. No
unresolved architecture blockers.** This is not certification of arbitrary-code
isolation, actual Metal inference after refactoring, or hardware-independent
performance.

## Material findings and resolutions

| Finding | Resolution |
|---|---|
| Muse doctor could succeed without its model or selected sandbox policy | Missing policy, executable, export or expected size now fail; unconfigured doctor remains weight-free |
| Imported judge entrypoint bypassed its direct-script sandbox guard | Execution function checks sandbox markers and rejects optimized Python before reading candidate input |
| Token-bearing JSONL replies bypassed finish validation | Finish reason is validated for every reply |
| Host wrappers referenced an untracked historical sandbox policy | Fresh-copy commands use the versioned policy and shared fail-closed launcher |
| Profile end timestamp evaluated before inference | Timestamp recorded after response; timing path corrected |
| Missing telemetry could look like zero memory or pass escalation | Missing/zero RSS and missing required swap observations fail the profile safety check |
| Model and SRT process groups could outlive CLI termination | Owned process-group cleanup and signal handling added; shared run lock added |
| Separate unit mocks did not prove real CLI/SRT integration | Clean-source CLI smoke added using a trusted canned JSONL worker, no models or legacy files |
| Archive exporter lacked direct SRT guard | Exporter rejects unsandboxed and optimized execution before reading artifacts |

Preserved architecture: frozen fixtures and level registry, model-neutral request
exchange, inference-owned backend normalization, isolated grading, explicit
intended pass counts, and task-clustered paired bootstrap statistics.

## Verification by the implementing agent

- CPU tests run under SRT, including reference/wrong answers, malicious syntax,
  transport validation, incomplete-run rejection and paired reporting.
- Source-only temporary copy: CLI → SRT evaluator → canned JSONL worker → report
  and compare. Ten-case profile also exercised on macOS.
- Model-free package wheel built successfully.
- Synthetic smoke outputs are discarded, not published as benchmark results.

## Remaining limitations

- Shared lock coordinates runs sharing `LOCALBENCH_DATA`, not unrelated programs.
- Shutdown is best-effort; remote cancellation is not guaranteed.
- Doctor checks model size; acquisition script separately verifies SHA-256.
- The Inkling backend still requires the compatible external vendor runtime.
- New portable telemetry supports RSS and macOS system swap, not every historical
  GPU/CPU/thermal/disk counter. System swap is not process attribution.
- Model-free tests do not prove fresh Metal inference equivalence. Historical
  performance is archived evidence with the documented power and workload
  confounds, not a newly rerun result.
