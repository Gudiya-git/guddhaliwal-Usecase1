"""Orchestrator + Supervisor.

Orchestrator (plain Python): run_id, PipelineState, phase selection, building tools,
scratchpad -> PipelineState copy, human approval gates, error handling, audit logging.
Supervisor (LLM, or fixed order offline): decides which agent-tools to call inside a phase.
"""
import uuid
from dataclasses import asdict, dataclass, field

from langchain_core.tools import StructuredTool

from agents.bronze_agent import run_bronze
from agents.common import run_react_agent
from agents.gold_agent import run_gold
from agents.profiler import run_profiler
from agents.reporter import run_reporter
from agents.silver_agent import run_silver
from agents.sttm_generator import run_sttm_agent
from core.audit import AuditLogger
from core.memory import store_document

SUPERVISOR_PROMPT = (
    "You are the Supervisor of a retail medallion data pipeline. For the current phase you are given "
    "agent tools. Call each needed tool once, in a sensible order, writing a clear goal for each call. "
    "Check every tool result; if one returns an error, adapt (retry once) and then report it.")

PHASE_STATUS = {1: "awaiting_bronze_approval", 2: "awaiting_silver_approval",
                3: "awaiting_gold_approval", 4: "complete"}


@dataclass
class PipelineState:
    """Handoff between phases / Streamlit calls."""
    run_id: str
    uploaded_files: list
    business_intent: str
    status: str = "created"
    profile_path: str | None = None
    sttm_bronze_path: str | None = None
    bronze_output_paths: list = field(default_factory=list)
    sttm_silver_path: str | None = None
    silver_output_paths: list = field(default_factory=list)
    sttm_gold_path: str | None = None
    gold_output_paths: list = field(default_factory=list)
    report_path: str | None = None
    report_summary: str | None = None
    error: str | None = None

    def to_dict(self):
        return asdict(self)


def create_state(uploaded_files, business_intent) -> PipelineState:
    state = PipelineState(run_id=str(uuid.uuid4()), uploaded_files=[str(f) for f in uploaded_files],
                          business_intent=business_intent)
    store_document(state.run_id, "intent", business_intent)
    AuditLogger(state.run_id).decision("orchestrator", f"Run created for intent: {business_intent}")
    return state


def next_phase(state: PipelineState) -> int | None:
    return {"created": 1, "approved_bronze": 2, "approved_silver": 3, "approved_gold": 4}.get(state.status)


def approve_sttm(state: PipelineState, layer: str, edited_df=None):
    """Human-in-the-loop gate: optionally save edits, then unlock the next phase."""
    if edited_df is not None:
        edited_df.to_csv(getattr(state, f"sttm_{layer}_path"), index=False)
    state.status = f"approved_{layer}"
    AuditLogger(state.run_id).decision("human", f"{layer.upper()} STTM approved")


def _supervise(state, phase, tools, scratchpad, required, offline_order, task):
    run_react_agent("supervisor", state.run_id, SUPERVISOR_PROMPT, tools,
                    f"Phase {phase}. {task}\nBusiness intent: {state.business_intent}",
                    {"phase": phase}, scratchpad, required, [(t, {"goal": "run"}) for t in offline_order])


def _wrap(name, doc, fn, scratchpad, key_map):
    """Turn a sub-agent runner into a Supervisor tool that copies results into the scratchpad."""
    def _run(goal: str = "") -> str:
        out = fn(goal or doc)
        scratchpad.update({k: out[k] for k in key_map if k in out})
        return f"{name} finished. Produced: {', '.join(key_map)}"
    return StructuredTool.from_function(_run, name=name, description=doc)


def run_phase(state: PipelineState, phase: int) -> PipelineState:
    audit, sp = AuditLogger(state.run_id), {}
    audit.phase_start(phase)
    try:
        rid, intent = state.run_id, state.business_intent
        if phase == 1:
            tools = [
                _wrap("run_data_profiler_agent", "Profile the raw CSV files.",
                      lambda g: run_profiler(state.uploaded_files, intent, rid, g), sp, ["profile_path"]),
                _wrap("run_bronze_sttm_agent", "Generate the Bronze STTM from the profile.",
                      lambda g: run_sttm_agent("bronze", [sp["profile_path"]], intent, rid, g), sp, ["sttm_bronze_path"])]
            req = ["profile_path", "sttm_bronze_path"]
        elif phase == 2:
            tools = [
                _wrap("run_bronze_agent", "Execute the approved Bronze STTM (CSV -> Parquet).",
                      lambda g: run_bronze(state.uploaded_files, state.sttm_bronze_path, rid, g), sp, ["bronze_output_paths"]),
                _wrap("run_silver_sttm_agent", "Generate the Silver STTM from Bronze Parquets.",
                      lambda g: run_sttm_agent("silver", sp["bronze_output_paths"], intent, rid, g), sp, ["sttm_silver_path"])]
            req = ["bronze_output_paths", "sttm_silver_path"]
        elif phase == 3:
            tools = [
                _wrap("run_silver_agent", "Execute the approved Silver STTM (cleansing).",
                      lambda g: run_silver(state.bronze_output_paths, state.sttm_silver_path, rid, g), sp, ["silver_output_paths"]),
                _wrap("run_gold_sttm_agent", "Generate the Gold STTM from Silver Parquets.",
                      lambda g: run_sttm_agent("gold", sp["silver_output_paths"], intent, rid, g), sp, ["sttm_gold_path"])]
            req = ["silver_output_paths", "sttm_gold_path"]
        elif phase == 4:
            tools = [
                _wrap("run_gold_agent", "Materialise the Gold tables from the approved Gold STTM.",
                      lambda g: run_gold(state.silver_output_paths, state.sttm_gold_path, intent, rid, g), sp, ["gold_output_paths"]),
                _wrap("run_reporter_agent", "Answer the business question and build the HTML report.",
                      lambda g: run_reporter(sp["gold_output_paths"], intent, rid, g), sp, ["report_path", "report_summary"])]
            req = ["gold_output_paths", "report_path"]
        else:
            raise ValueError("phase must be 1-4")
        _supervise(state, phase, tools, sp, req, tools, f"Run the tools needed for phase {phase}.")
        for k, v in sp.items():  # scratchpad -> PipelineState, then scratchpad is discarded
            setattr(state, k, v)
        state.status = PHASE_STATUS[phase]
        state.error = None
        audit.phase_complete(phase, {k: v for k, v in sp.items() if k != "report_summary"})
    except Exception as exc:
        state.status, state.error = "failed", repr(exc)
        audit.phase_fail(phase, repr(exc))
    return state
