"""Streamlit UI: upload -> run phase -> review/approve STTM -> ... -> report."""
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from agents.orchestrator import PipelineState, approve_sttm, create_state, next_phase, run_phase
from core.audit import AuditLogger
from core.config import DIRS, SAMPLE_DIR, llm_mode

st.set_page_config(page_title="Retail Medallion Pipeline", layout="wide")
st.title("Retail Medallion Pipeline - Agentic Workflow")
st.caption(f"Bronze -> Silver -> Gold -> Report   |   Mode: {llm_mode()}")

PHASES = {1: "Profile raw data + Bronze STTM", 2: "Bronze ingestion + Silver STTM",
          3: "Silver cleansing + Gold STTM", 4: "Gold tables + Executive report"}
GATES = {"awaiting_bronze_approval": ("bronze", "sttm_bronze_path"),
         "awaiting_silver_approval": ("silver", "sttm_silver_path"),
         "awaiting_gold_approval": ("gold", "sttm_gold_path")}

state: PipelineState | None = st.session_state.get("state")

with st.sidebar:
    st.header("1. Input")
    use_sample = st.checkbox("Use bundled sample data", value=True)
    uploads = None if use_sample else st.file_uploader("Raw CSV files", type="csv", accept_multiple_files=True)
    intent = st.text_area("Business question",
                          "Which product categories and regions drive the most revenue, and how do sales trend by month?")
    if st.button("Start new run", type="primary"):
        if use_sample:
            files = sorted(SAMPLE_DIR.glob("*.csv"))
        else:
            files = []
            for up in uploads or []:
                dest = DIRS["uploads"] / up.name
                dest.write_bytes(up.getbuffer())
                files.append(dest)
        if not files:
            st.error("No CSV files found. Run `python generate_sample_data.py` or upload files.")
        else:
            st.session_state["state"] = create_state(files, intent)
            st.rerun()

if state is None:
    st.info("Choose input data and click **Start new run**.")
    st.stop()

st.write(f"**Run:** `{state.run_id}`   **Status:** `{state.status}`")
if state.error:
    st.error(state.error)

phase = next_phase(state)
if phase:
    if st.button(f"Run phase {phase}: {PHASES[phase]}"):
        with st.spinner("Agents working..."):
            st.session_state["state"] = run_phase(state, phase)
        st.rerun()

if state.status in GATES:  # Human-in-the-loop approval gate
    layer, attr = GATES[state.status]
    st.subheader(f"Review {layer.upper()} STTM (editable)")
    edited = st.data_editor(pd.read_csv(getattr(state, attr)), num_rows="dynamic", use_container_width=True)
    if st.button(f"Approve {layer.upper()} STTM"):
        approve_sttm(state, layer, edited)
        st.rerun()

if state.status == "complete" and state.report_path:
    st.success("Pipeline complete")
    components.html(open(state.report_path, encoding="utf-8").read(), height=1400, scrolling=True)
    st.download_button("Download report", open(state.report_path, "rb"), "retail_report.html")

with st.expander("Audit log"):
    st.json(AuditLogger(state.run_id).read())
