from typing import Dict, Any

class FilesystemAgent:
    def sense(self, telemetry: dict) -> Any:
        return telemetry.get("newconnections", []) or telemetry.get("fswrites", 0)
    def assess(self, data) -> dict:
        count = data if isinstance(data, int) else len(data)
        return {"channel": "fs", "score": round(count * 1.5, 2)}

class NetworkAgent:
    def sense(self, telemetry: dict) -> Any:
        return telemetry.get("networkattempts", 0)
    def assess(self, data) -> dict:
        return {"channel": "net", "score": round(float(data) * 4.0, 2)}

class ProcessAgent:
    def sense(self, telemetry: dict) -> Any:
        return telemetry.get("procspawns", 0)
    def assess(self, data) -> dict:
        return {"channel": "proc", "score": round(float(data) * 2.0, 2)}

class ResourceAgent:
    def sense(self, telemetry: dict) -> Any:
        return telemetry.get("peakcpu", 0.0)
    def assess(self, data) -> dict:
        return {"channel": "resource", "score": round(max(0, float(data) - 80) * 0.1, 2)}

class Orchestrator:
    def __init__(self):
        self.agents = [FilesystemAgent(), NetworkAgent(), ProcessAgent(), ResourceAgent()]

    def fuse(self, telemetry: dict) -> dict:
        reports = [a.assess(a.sense(telemetry)) for a in self.agents]
        total   = sum(r["score"] for r in reports)
        if total >= 15:   decision = "terminate"
        elif total >= 8:  decision = "restrict"
        elif total >= 4:  decision = "pause"
        else:             decision = "continue"
        return {"total": round(total, 2), "decision": decision, "reports": reports}