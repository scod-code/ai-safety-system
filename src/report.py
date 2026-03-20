import json, os
from datetime import datetime


def generate_report(
    score: float,
    breakdown: dict,
    telemetry: dict,
    static_features: dict,
    script_name: str = "<unknown>",
    label: str = "CLEAN"
) -> dict:
    """
    Returns a structured report dict — both human-readable and MongoDB-storable.
    Confidence is normalised to 0.0–1.0 from the raw risk score.
    """
    confidence = round(min(score / 20.0, 1.0), 3)   # 20 = practical ceiling

    indicators = []
    if static_features.get("eval_exec", 0):
        indicators.append("eval/exec usage detected in static analysis")
    if static_features.get("subprocess_calls", 0):
        indicators.append(f"subprocess calls: {static_features['subprocess_calls']}")
    if static_features.get("risky_imports", 0):
        indicators.append(f"risky imports: {static_features['risky_imports']}")
    if static_features.get("network_calls", 0):
        indicators.append("network library calls detected")
    if telemetry.get("networkattempts", 0):
        indicators.append(f"runtime network attempts: {telemetry['networkattempts']}")
    if telemetry.get("timedout", 0):
        indicators.append("execution timed out — possible infinite loop or fork bomb")
    if telemetry.get("stderrnonempty", 0):
        indicators.append("stderr output detected during execution")

    if label in ("CRITICAL", "HIGH"):
        action = "Immediate restriction — do not execute outside sandbox."
    elif label == "MEDIUM":
        action = "Manual review required — check flagged indicators before use."
    elif label == "LOW":
        action = "Low risk — monitor on next execution."
    else:
        action = "No action required — consistent with benign code."

    lines = [
        f"Behavioural Risk Classification: {label}  (confidence {confidence:.2f})",
        "",
        "Observed indicators:"
    ]
    for ind in indicators:
        lines.append(f"  - {ind}")
    if not indicators:
        lines.append("  None — no risk signals detected.")
    lines += [
        "",
        "Primary risk contributors:"
    ]
    for k, v in sorted(breakdown.items(), key=lambda x: -x[1]):
        lines.append(f"  {k}: {v}")
    if not breakdown:
        lines.append("  None.")
    lines += ["", f"Recommended action: {action}"]

    return {
        "script_name":  script_name,
        "timestamp":    datetime.utcnow().isoformat() + "Z",
        "label":        label,
        "score":        score,
        "confidence":   confidence,
        "indicators":   indicators,
        "breakdown":    breakdown,
        "action":       action,
        "explanation":  "\n".join(lines)
    }


def save_report(report: dict, outdir: str = "outputs") -> str:
    os.makedirs(outdir, exist_ok=True)
    safe = report["script_name"].replace("/", "_").replace("\\", "_")
    path = f"{outdir}/{safe}_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path


def print_report(report: dict) -> None:
    print(report["explanation"])

def generate_behavioral_report(
    telemetry: dict,
    score: float,
    breakdown: dict,
    label: str,
    script_name: str = "<unknown>"
) -> str:
    """Lab 10-style behavioral explanation — richer than basic report."""
    from datetime import datetime
    lines = []
    lines.append(f"Behavioral Risk Classification: {label}  (confidence score: {score:.2f})")
    lines.append(f"Script: {script_name}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("Observed Indicators:")

    if telemetry.get("networkattempts", 0) > 0:
        lines.append(f"  - Outbound network connections detected: {telemetry['networkattempts']}")
    if telemetry.get("timedout", 0):
        lines.append("  - Script exceeded sandbox timeout — potential fork bomb or infinite loop")
    if telemetry.get("procspawns", 0) > 0:
        lines.append(f"  - Subprocess spawns detected: {telemetry['procspawns']}")
    if telemetry.get("stderrnonempty", 0):
        lines.append("  - Non-empty stderr — runtime errors or crash output present")

    lines.append("")
    lines.append("Score Breakdown:")
    for k, v in sorted(breakdown.items(), key=lambda x: -x[1]):
        lines.append(f"  {k:<40} {v:>6.2f}")

    lines.append("")
    lines.append("Primary Risk Contributors:")
    for k, v in sorted(breakdown.items(), key=lambda x: -x[1])[:3]:
        if v > 0:
            lines.append(f"  - {k}: {v}")

    lines.append("")
    lines.append("Recommended Action:")
    if score >= 15 or label == "CRITICAL":
        lines.append("  TERMINATE — Do not execute. Forensic capture advised.")
    elif score >= 8 or label == "HIGH":
        lines.append("  RESTRICT — Manual review required before any execution.")
    elif score >= 4 or label == "MEDIUM":
        lines.append("  PAUSE — Flag for review. Proceed only under supervision.")
    else:
        lines.append("  CONTINUE — Consistent with benign code. Monitor passively.")

    return "\n".join(lines)
