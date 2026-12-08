"""Tiny document store (intent + reports) available for agent context retrieval."""
import json
from datetime import datetime

from core.config import DIRS

_FILE = DIRS["memory"] / "documents.json"


def store_document(run_id: str, kind: str, content, metadata: dict | None = None):
    docs = json.loads(_FILE.read_text()) if _FILE.exists() else []
    docs.append({"run_id": run_id, "kind": kind, "content": content,
                 "metadata": metadata or {}, "stored_at": datetime.now().isoformat(timespec="seconds")})
    _FILE.write_text(json.dumps(docs, indent=2, default=str))


def get_documents(run_id: str | None = None, kind: str | None = None) -> list:
    docs = json.loads(_FILE.read_text()) if _FILE.exists() else []
    return [d for d in docs if (run_id is None or d["run_id"] == run_id)
            and (kind is None or d["kind"] == kind)]
