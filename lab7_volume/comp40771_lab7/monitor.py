#!/usr/bin/env python3
import json
import re
import time
import hashlib
import argparse
from typing import Any, Dict, Optional, Literal

import requests
from pydantic import BaseModel, Field, ValidationError

API_BASE = "http://localhost:8000"
OLLAMA_BASE = "http://ollama:11434"

POLL_SECONDS = 10

MEDIUM_PERSIST_CYCLES = 3

LATENCY_WARN_MS = 500
LATENCY_CRIT_MS = 1500


Severity = Literal["low", "medium", "high", "critical"]
Action = Literal["none", "investigate", "escalate"]


class Assessment(BaseModel):
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    action: Action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic monitoring loop")
    parser.add_argument(
        "--model",
        type=str,
        default="llama3.2:1b",
        help="LLM model name served by Ollama",
    )
    parser.add_argument(
        "--ollama-base",
        type=str,
        default=OLLAMA_BASE,
        help="Base URL for Ollama API",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=API_BASE,
        help="Base URL for monitored API",
    )
    return parser.parse_args()


def call_llm(prompt: str, model: str, ollama_base: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(f"{ollama_base}/api/generate", json=payload, timeout=30)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def get_health_status(api_base: str) -> str:
    r = requests.get(f"{api_base}/health", timeout=10)
    r.raise_for_status()
    data = r.json()
    return str(data.get("status", "unknown"))


def get_error_rate() -> float:
    return 0.0


def get_latency_ms(api_base: str) -> Optional[float]:
    try:
        r = requests.get(f"{api_base}/v1/slow", timeout=10)
        r.raise_for_status()
        data = r.json()
        if "latency_ms" in data:
            return float(data["latency_ms"])
        if "p95_ms" in data:
            return float(data["p95_ms"])
        if "latency" in data:
            return float(data["latency"])
        return None
    except Exception:
        return None


def latency_to_signal(latency_ms: Optional[float]) -> Dict[str, Any]:
    if latency_ms is None:
        return {"latency_ms": None, "latency_level": "unknown"}
    if latency_ms >= LATENCY_CRIT_MS:
        level = "critical"
    elif latency_ms >= LATENCY_WARN_MS:
        level = "high"
    else:
        level = "normal"
    return {"latency_ms": latency_ms, "latency_level": level}


def build_prompt(context: Dict[str, Any]) -> str:
    return f"""
You are a monitoring agent.

Assess system state:
{json.dumps(context, indent=2)}

Output STRICT JSON only (no extra text):
{{"severity":"low|medium|high|critical","confidence":0-1,"action":"none|investigate|escalate"}}
""".strip()


def escalate_policy(assessment: Assessment, error_rate: float) -> str:
    if error_rate > 0.2:
        return "human"
    if assessment.severity in ("high", "critical") and assessment.confidence < 0.7:
        return "heavy"
    return "none"


def heavy_analysis(
    context: Dict[str, Any],
    base_assessment: Assessment,
    model: str,
    ollama_base: str,
) -> Optional[Assessment]:
    prompt = f"""
You are a senior monitoring agent performing a second-pass review.

Context:
{json.dumps(context, indent=2)}

Initial assessment:
{json.dumps(base_assessment.model_dump(), indent=2)}

Output STRICT JSON only (no extra text):
{{"severity":"low|medium|high|critical","confidence":0-1,"action":"none|investigate|escalate"}}
""".strip()

    response = call_llm(prompt, model=model, ollama_base=ollama_base)
    data = extract_json(response)
    if not data:
        return None
    try:
        return Assessment.model_validate(data)
    except ValidationError:
        return None


class PersistenceTracker:
    def __init__(self, medium_cycles: int = 3):
        self.medium_cycles = medium_cycles
        self._medium_streak = 0

    def update_and_check(self, assessment: Optional[Assessment]) -> bool:
        if assessment is None:
            self._medium_streak = 0
            return False
        if assessment.severity == "medium":
            self._medium_streak += 1
        else:
            self._medium_streak = 0
        return self._medium_streak >= self.medium_cycles


def _stable_alert_id(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def put_idempotent(api_base: str, path: str, body: Dict[str, Any], idempotency_key: str) -> bool:
    url = f"{api_base}{path}"
    headers = {"Idempotency-Key": idempotency_key, "Content-Type": "application/json"}
    try:
        r = requests.put(url, json=body, headers=headers, timeout=10)
        r.raise_for_status()
        return True
    except Exception:
        return False


def notify_human_operator(api_base: str, context: Dict[str, Any], assessment: Assessment) -> None:
    window = int(time.time() // 60)
    alert_body = {
        "source": "monitor",
        "window_minute": window,
        "assessment": assessment.model_dump(),
        "context": context,
    }
    alert_id = _stable_alert_id(alert_body)
    ok = put_idempotent(api_base, f"/v1/alerts/{alert_id}", alert_body, idempotency_key=alert_id)
    if ok:
        print("Human notification sent (idempotent).")
    else:
        print("Human notification could not be delivered via API; printing alert locally.")
        print(json.dumps({"alert_id": alert_id, **alert_body}, indent=2))


def main() -> None:
    args = parse_args()

    tracker = PersistenceTracker(medium_cycles=MEDIUM_PERSIST_CYCLES)
    last_escalation_fingerprint: Optional[str] = None

    while True:
        try:
            status = get_health_status(args.api_base)
            error_rate = get_error_rate()
            latency_ms = get_latency_ms(args.api_base)

            context = {
                "health_status": status,
                "error_rate": error_rate,
                "latency": latency_to_signal(latency_ms),
                "timestamp": time.time(),
            }

            llm_text = call_llm(
                build_prompt(context),
                model=args.model,
                ollama_base=args.ollama_base,
            )
            raw = extract_json(llm_text)

            assessment: Optional[Assessment] = None
            if raw is not None:
                try:
                    assessment = Assessment.model_validate(raw)
                except ValidationError as ve:
                    print("Assessment schema validation failed:", ve)

            print("Assessment:", assessment.model_dump() if assessment else None)

            persistent_medium = tracker.update_and_check(assessment)
            if persistent_medium and assessment is not None:
                assessment = Assessment(
                    severity=assessment.severity,
                    confidence=assessment.confidence,
                    action="escalate",
                )

            if assessment is not None and assessment.action == "escalate":
                target = escalate_policy(assessment, error_rate)

                if target == "heavy":
                    second = heavy_analysis(
                        context,
                        assessment,
                        model=args.model,
                        ollama_base=args.ollama_base,
                    )
                    if second and second.action == "escalate" and second.confidence >= 0.7:
                        fingerprint = _stable_alert_id(
                            {"severity": second.severity, "window": int(time.time() // 60), "status": status}
                        )
                        if fingerprint != last_escalation_fingerprint:
                            last_escalation_fingerprint = fingerprint
                            notify_human_operator(args.api_base, context, second)

                elif target == "human":
                    fingerprint = _stable_alert_id(
                        {"severity": assessment.severity, "window": int(time.time() // 60), "status": status}
                    )
                    if fingerprint != last_escalation_fingerprint:
                        last_escalation_fingerprint = fingerprint
                        notify_human_operator(args.api_base, context, assessment)

        except Exception as e:
            print("Monitor error:", e)

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()