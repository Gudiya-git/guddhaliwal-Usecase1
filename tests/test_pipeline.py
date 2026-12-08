"""End-to-end test in offline mode:  python -m tests.test_pipeline"""
import os
os.environ["LLM_PROVIDER"] = "offline"
from pathlib import Path

import pandas as pd

from agents.orchestrator import approve_sttm, create_state, next_phase, run_phase
from core.config import SAMPLE_DIR

files = sorted(SAMPLE_DIR.glob("*.csv"))
assert files, "run: python generate_sample_data.py"
state = create_state(files, "Which product categories and regions drive the most revenue, and how do sales trend by month?")
for layer in ["bronze", "silver", "gold", None]:
    phase = next_phase(state)
    state = run_phase(state, phase)
    assert state.status != "failed", state.error
    print(f"phase {phase} ->", state.status)
    if layer:
        approve_sttm(state, layer)

silver = pd.read_parquet([p for p in state.silver_output_paths if "sales" in p][0])
assert silver.iloc[:, 0].name.startswith("pk_") and silver["transaction_id"].is_unique
assert silver.isna().sum().sum() == 0
print("silver sales rows:", len(silver), "| gold tables:", [Path(p).name for p in state.gold_output_paths])
print("report:", state.report_path)
print("summary:", state.report_summary)
