"""AgentTrace - persists what each agent planned, called and produced."""
import json
import time
from datetime import datetime

from core.config import DIRS


class AgentTrace:
    def __init__(self, agent: str, run_id: str, inputs: dict | None = None):
        self.agent, self.run_id = agent, run_id
        self.record = {"agent": agent, "run_id": run_id, "input": inputs or {},
                       "plan": "", "tool_calls": [], "reasoning_steps": [],
                       "output": None, "duration_seconds": None, "status": "running",
                       "error": None, "started_at": datetime.now().isoformat(timespec="seconds")}
        self._t0 = time.time()

    def extract_from_messages(self, messages):
        """Parse a LangGraph result['messages'] list (Human/AI/Tool messages)."""
        for m in messages:
            kind = type(m).__name__
            content = m.content if isinstance(m.content, str) else json.dumps(m.content, default=str)
            self.record["reasoning_steps"].append({"type": kind, "content": content[:2000]})
            if kind == "AIMessage":
                if content and not self.record["plan"]:
                    self.record["plan"] = content[:1000]
                for tc in getattr(m, "tool_calls", []) or []:
                    self.record["tool_calls"].append({"name": tc.get("name"), "args": tc.get("args")})

    def add_offline_call(self, name: str, args: dict, result: str):
        self.record["tool_calls"].append({"name": name, "args": args})
        self.record["reasoning_steps"].append({"type": "ToolMessage", "content": str(result)[:2000]})

    def finish(self, output=None, status: str = "success", error: str | None = None):
        self.record.update(output=output, status=status, error=error,
                           duration_seconds=round(time.time() - self._t0, 2))
        path = DIRS["traces"] / f"trace_{self.agent}_{self.run_id[:8]}.json"
        history = json.loads(path.read_text()) if path.exists() else []
        history.append(self.record)
        path.write_text(json.dumps(history, indent=2, default=str))
