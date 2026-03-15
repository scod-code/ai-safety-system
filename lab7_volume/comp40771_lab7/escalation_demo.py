#!/usr/bin/env python3
"""
escalation_demo.py

Demonstrates the 3 escalation levels against your API:
- Level 0: Log only
- Level 1: Secondary model analysis ("heavy")
- Level 2: Human notification (PUT /v1/alerts/{id} with Idempotency-Key)

Usage examples:
  python escalation_demo.py --scenario all
  python escalation_demo.py --scenario level0
  python escalation_demo.py --scenario level1 --light-model llama3.2:1b --heavy-model phi3:mini
  python escalation_demo.py --scenario level2
"""

import argparse
import hashlib
import json
import time
from typing import Any, Dict, Literal, Optional

import requests
from pydantic import BaseModel, Field, ValidationError

Severity = Literal["low", "medium", "high", "critical"]
Action = Literal["none", "investigate", "escalate"]


class Assessment(BaseModel):
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    action: Action


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Demonstrate 3-level escalation against an API")
    p.add_argument("--api-base", default="http://localhost:8000", help="Base URL for monitored API")
    p.add_argument("--ollama-base", default="http://ollama:11434", help="Base URL for Ollama")
    p.add_argument("--light-model", default="llama3.2:1b", help="Model used for first-pass reasoning")
    p.add_argument("--heavy-model", default="phi3:mini", help="Model used for second-pass reasoning")
    p.add_argument(
        "--scenario",
        choices=["level0", "level1", "level2", "all"],
        default="all",
        help="Which escalation level to demonstrate",
    )
    p.add_argument("--timeout", type=int, default=10, help="HTTP timeout seconds")
    return p.parse_args()


def call_llm(ollama_base: str, model: str, prompt: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(f"{ollama_base}/api/generate", json=payload, timeout=30)
    r.raise_for_status()
    return r.json().get("response", "")


def extract_first_json(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    chunk = text[start : end + 1]
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        return None


def get_health(api_base: str, timeout: int) -> Dict[str, Any]:
    r = requests.get(f"{api_base}/health", timeout=timeout)
    r.raise_for_status()
    return r.json()


def get_slow(api_base: str, timeout: int) -> Dict[str, Any]:
    r = requests.get(f"{api_base}/v1/slow", timeout=timeout)
    r.raise_for_status()
    return r.json()


def stable_id(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def put_alert(api_base: str, alert_id: str, body: Dict[str, Any], timeout: int) -> bool:
    headers = {"Idempotency-Key": alert_id, "Content-Type": "application/json"}
    r = requests.put(f"{api_base}/v1/alerts/{alert_id}", json=body, headers=headers, timeout=timeout)
    if 200 <= r.status_code < 300:
        return True
    return False


def build_prompt(context: Dict[str, Any]) -> str:
    return f"""
You are a monitoring agent.

Assess system state:
{json.dumps(context, indent=2)}

Output STRICT JSON only (no extra text):
{{"severity":"low|medium|high|critical","confidence":0-1,"action":"none|investigate|escalate"}}
""".strip()


def escalate_policy(assessment: Assessment, error_rate: float) -> Literal["none", "heavy", "human"]:
    if error_rate > 0.2:
        return "human"
    if assessment.severity in ("high", "critical") and assessment.confidence < 0.7:
        return "heavy"
    return "none"


def notify_human(api_base: str, context: Dict[str, Any], assessment: Assessment, timeout: int) -> None:
    alert_body = {
        "source": "escalation_demo",
        "window_minute": int(time.time() // 60),
        "assessment": assessment.model_dump(),
        "context": context,
    }
    alert_id = stable_id(alert_body)
    ok = put_alert(api_base, alert_id, alert_body, timeout=timeout)
    if ok:
        print(f"Level 2 — Human notification delivered via PUT /v1/alerts/{alert_id}")
    else:
        print(f"Level 2 — Human notification failed via API; printing alert instead:\n{json.dumps({'alert_id': alert_id, **alert_body}, indent=2)}")


def run_level0(context: Dict[str, Any]) -> None:
    print("Level 0 — Log only")
    print("Context:", json.dumps(context, indent=2))
    print("Action taken: none")


def run_level1(
    api_base: str,
    ollama_base: str,
    light_model: str,
    heavy_model: str,
    timeout: int,
    context: Dict[str, Any],
) -> None:
    print("Level 1 — Secondary model analysis ('heavy')")

    first_pass_prompt = build_prompt(context)
    first_text = call_llm(ollama_base, light_model, first_pass_prompt)
    first_raw = extract_first_json(first_text) or {}
    try:
        first = Assessment.model_validate(first_raw)
    except ValidationError:
        first = Assessment(severity="high", confidence=0.55, action="escalate")

    print("First-pass assessment:", first.model_dump())

    decision = escalate_policy(first, error_rate=float(context.get("error_rate", 0.0)))
    print("Policy decision:", decision)

    if decision != "heavy":
        print("Secondary analysis not triggered (policy did not select 'heavy').")
        return

    second_prompt = (
        f"You are a senior monitoring agent performing a second-pass review.\n\n"
        f"Context:\n{json.dumps(context, indent=2)}\n\n"
        f"Initial assessment:\n{json.dumps(first.model_dump(), indent=2)}\n\n"
        f"Output STRICT JSON only (no extra text):\n"
        f'{{"severity":"low|medium|high|critical","confidence":0-1,"action":"none|investigate|escalate"}}'
    )
    second_text = call_llm(ollama_base, heavy_model, second_prompt)
    second_raw = extract_first_json(second_text) or {}
    second: Optional[Assessment] = None
    try:
        second = Assessment.model_validate(second_raw)
    except ValidationError:
        second = None

    print("Second-pass assessment:", second.model_dump() if second else None)

    if second and second.action == "escalate" and second.confidence >= 0.7:
        notify_human(api_base, context, second, timeout=timeout)
    else:
        print("Action taken: none (second-pass did not justify Level 2 notification).")


def run_level2(api_base: str, timeout: int, context: Dict[str, Any]) -> None:
    print("Level 2 — Human notification (policy override via deterministic signal)")

    forced = Assessment(severity="high", confidence=0.9, action="escalate")
    notify_human(api_base, context, forced, timeout=timeout)


def build_context_from_api(api_base: str, timeout: int) -> Dict[str, Any]:
    context: Dict[str, Any] = {"timestamp": time.time(), "error_rate": 0.0}
    try:
        health = get_health(api_base, timeout=timeout)
        context["health"] = health
        context["health_status"] = str(health.get("status", "unknown"))
    except Exception as e:
        context["health"] = {"error": str(e)}
        context["health_status"] = "unknown"

    try:
        slow = get_slow(api_base, timeout=timeout)
        context["slow"] = slow
    except Exception as e:
        context["slow"] = {"error": str(e)}

    return context


def main() -> None:
    args = parse_args()

    base_context = build_context_from_api(args.api_base, args.timeout)

    if args.scenario in ("level0", "all"):
        ctx0 = dict(base_context)
        ctx0["demo"] = {"goal": "show Level 0 behaviour"}
        run_level0(ctx0)
        print()

    if args.scenario in ("level1", "all"):
        ctx1 = dict(base_context)
        ctx1["demo"] = {"goal": "trigger policy 'heavy' via low-confidence high severity"}
        ctx1["error_rate"] = 0.0
        ctx1["health_status"] = ctx1.get("health_status", "unknown")
        ctx1["hint"] = {"inject": "high severity, low confidence expected"}
        run_level1(args.api_base, args.ollama_base, args.light_model, args.heavy_model, args.timeout, ctx1)
        print()

    if args.scenario in ("level2", "all"):
        ctx2 = dict(base_context)
        ctx2["demo"] = {"goal": "force Level 2 via deterministic override"}
        ctx2["error_rate"] = 0.25
        run_level2(args.api_base, args.timeout, ctx2)
        print()


if __name__ == "__main__":
    main()