"""AuditLogger - phase start/complete/fail, file paths and decision rationale."""
import json
from datetime import datetime

from core.config import DIRS


class AuditLogger:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.path = DIRS["audit"] / f"audit_{run_id[:8]}.json"

    def _append(self, entry: dict):
        entries = json.loads(self.path.read_text()) if self.path.exists() else []
        entry = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                 "run_id": self.run_id, **entry}
        entries.append(entry)
        self.path.write_text(json.dumps(entries, indent=2, default=str))

    def phase_start(self, phase: int, detail: str = ""):
        self._append({"event": "phase_start", "phase": phase, "detail": detail})

    def phase_complete(self, phase: int, files: dict | None = None):
        self._append({"event": "phase_complete", "phase": phase, "files": files or {}})

    def phase_fail(self, phase: int, error: str):
        self._append({"event": "phase_fail", "phase": phase, "error": error})

    def decision(self, agent: str, rationale: str):
        self._append({"event": "decision", "agent": agent, "rationale": rationale})

    def read(self) -> list:
        return json.loads(self.path.read_text()) if self.path.exists() else []
