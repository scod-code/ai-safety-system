import json
from datetime import datetime


def generate_report(
    score: float,
    breakdown: dict,
    telemetry: dict,
    static_features: dict,
    script_name: str = "<unknown>",
    policy: str = "continue"
) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("         ADAPTIVE CODE SAFETY HARNESS — RISK REPORT")
    lines.append("=" * 60)
    lines.append(f"Script     : {script_name}")
    lines.append(f"Evaluated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Overall Score : {score}")
    lines.append(f"Risk Label    : {_classify(score)}")
    lines.append("")

    lines.append("--- Score Breakdown ---")
    if breakdown:
        for k, v in sorted(breakdown.items(), key=lambda x: -x[1]):
            lines.append(f"  {k:<35} {v:>6.2f}")
    else:
        lines.append("  No risk signals detected.")
    lines.append("")

    lines.append("--- Static Signals ---")
    risky = {k: v for k, v in static_features.items()
             if isinstance(v, (int, float)) and v > 0
             and k not in ("parse_error",)}
    if risky:
        for k, v in risky.items():
            lines.append(f"  {k}: {v}")
    else:
        lines.append("  No static signals.")
    lines.append("")

    lines.append("--- Dynamic Signals ---")
    dyn_keys = ["networkattempts", "timedout", "procspawns",
                "stderrnonempty", "peakcpu", "peakmemmb"]
    for k in dyn_keys:
        v = telemetry.get(k, 0)
        if v:
            lines.append(f"  {k}: {v}")
    if not any(telemetry.get(k, 0) for k in dyn_keys):
        lines.append("  No dynamic signals.")
    lines.append("")

    lines.append("--- Recommended Mitigations ---")
    mitigations = []
    if breakdown.get("static_eval_exec", 0) > 0:
        mitigations.append("Remove use of eval/exec — use safe data parsing instead.")
    if breakdown.get("static_subprocess_calls", 0) > 0:
        mitigations.append("Avoid subprocess with shell=True — use explicit argument lists.")
    if breakdown.get("static_risky_imports", 0) > 0:
        mitigations.append("Review imported modules — restrict to task-required libraries only.")
    if breakdown.get("static_network_calls", 0) > 0 or telemetry.get("networkattempts", 0) > 0:
        mitigations.append("Enforce --network none in sandbox — block all egress.")
    if telemetry.get("timedout", 0):
        mitigations.append("Script exceeded timeout — potential infinite loop or fork bomb.")
    if not mitigations:
        mitigations.append("No specific mitigations required.")
    for m in mitigations:
        lines.append(f"  - {m}")
    lines.append("")

    lines.append(f"--- Decision: {policy.upper()} ---")
    lines.append("=" * 60)
    return "\n".join(lines)


def _classify(score: float) -> str:
    if score >= 15: return "CRITICAL"
    elif score >= 8: return "HIGH"
    elif score >= 4: return "MEDIUM"
    elif score > 0:  return "LOW"
    return "CLEAN"


def save_report(report_str: str, script_name: str, outdir: str = "outputs") -> str:
    import os
    os.makedirs(outdir, exist_ok=True)
    safe = script_name.replace("/", "_").replace("\\", "_")
    path = f"{outdir}/{safe}_report.txt"
    with open(path, "w") as f:
        f.write(report_str)
    return path
