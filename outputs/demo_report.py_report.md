## Risk Report
**Script:** demo_report.py
**Evaluated:** 2026-03-21 14:33:09
**Overall Score:** 12.5
**Risk Label:** HIGH

### Score Breakdown
- `static_risky_imports`: 4.0
- `static_eval_exec`: 3.0
- `static_subprocess_calls`: 2.5
- `dynamic_exitcode`: 1.0
- `dynamic_networkattempts`: 1.0
- `dynamic_stderrnonempty`: 1.0

### Static Signals
- `risky_imports`: 2
- `eval_exec`: 1
- `subprocess_calls`: 1

### Dynamic Signals
- `exitcode`: 1
- `networkattempts`: 1
- `stderrnonempty`: 1

### Recommended Mitigations
- Remove use of `eval`/`exec`; use safe parsing alternatives.
- Avoid `subprocess` unless absolutely necessary; never use `shell=True`.
- Review imported modules and restrict to task-required libraries only.
- Enforce `--network none` and investigate outbound connection attempts.
- Inspect stderr output for crashes, parsing failures, or blocked operations.

### Decision: `RESTRICT`