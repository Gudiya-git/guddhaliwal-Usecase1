"""Shared helpers: ReAct agent runner with an offline fallback, naming utils."""
import json
import re
from pathlib import Path

from core.config import get_llm
from core.observability import AgentTrace

PLAN_PROMPT = (
    "Follow this loop strictly: THINK about the goal -> INSPECT with the inspect tool "
    "-> state your PLAN in one or two sentences -> ACT by calling the execution tool "
    "-> VERIFY the result and finish with a short summary. Never invent file paths; "
    "the tools already know them."
)


def snake(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    return name or "col"


def table_name(path) -> str:
    stem = Path(path).stem
    for suffix in ("_bronze", "_silver"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return snake(stem)


def _build_agent(llm, tools, system_prompt):
    try:  # langchain >= 1.0
        from langchain.agents import create_agent
        return create_agent(llm, tools, system_prompt=system_prompt)
    except ImportError:  # older stacks
        from langgraph.prebuilt import create_react_agent
        return create_react_agent(llm, tools, prompt=system_prompt)


def run_react_agent(name, run_id, system_prompt, tools, task, inputs,
                    scratchpad, required_keys, offline_sequence):
    """Run one agent.

    * With an LLM: ReAct loop (create_agent). If the LLM finishes without
      producing the required scratchpad keys, the offline sequence runs as a
      safety net so a weak model can't break the pipeline.
    * Without an LLM: tools in `offline_sequence` ([(tool, args), ...]) run in order.
    Returns the agent's final text.
    """
    trace = AgentTrace(name, run_id, inputs)
    final = ""
    try:
        llm = get_llm()
        if llm is not None:
            agent = _build_agent(llm, tools, system_prompt + "\n\n" + PLAN_PROMPT)
            result = agent.invoke({"messages": [("user", task)]})
            trace.extract_from_messages(result["messages"])
            last = result["messages"][-1].content
            final = last if isinstance(last, str) else json.dumps(last)
        missing = [k for k in required_keys if k not in scratchpad]
        if missing:
            if llm is not None:
                trace.record["reasoning_steps"].append(
                    {"type": "Fallback", "content": f"LLM did not produce {missing}; running tools directly."})
            for tool, args in offline_sequence:
                out = tool.invoke(args)
                trace.add_offline_call(tool.name, args, out)
            final = final or "Completed in offline mode."
        trace.finish(output={k: scratchpad.get(k) for k in required_keys})
        return final
    except Exception as exc:
        trace.finish(status="failed", error=repr(exc))
        raise
