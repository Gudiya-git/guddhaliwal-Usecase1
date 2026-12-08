"""Agent 3 - Bronze: ingest raw CSV -> Parquet exactly as received (+ audit columns)."""
import json
from datetime import datetime

import pandas as pd
from langchain_core.tools import tool

from agents.common import run_react_agent, table_name
from core.config import DIRS

SYSTEM_PROMPT = ("You are the Bronze Agent. Ingest raw CSVs into the Bronze layer using the approved "
                 "Bronze STTM. Inspect first, state your plan, then run the ingestion tool.")


def apply_bronze_rules(input_files, sttm_path, run_id) -> list:
    sttm = pd.read_csv(sttm_path)
    outputs = []
    for f in input_files:
        name = f.name if hasattr(f, "name") else str(f).split("/")[-1]
        rules = sttm[sttm["source_file"] == name]
        df = pd.read_csv(f)
        rename = {r.source_column: r.target_column for r in rules.itertuples() if r.source_column in df.columns}
        out = df[list(rename)].rename(columns=rename)
        out["_source_file"], out["_run_id"] = name, run_id
        out["_ingested_at"] = datetime.now().isoformat(timespec="seconds")
        path = DIRS["bronze"] / f"{table_name(f)}_bronze.parquet"
        out.to_parquet(path, index=False)
        outputs.append(str(path))
    return outputs


def make_bronze_tools(input_files, sttm_path, run_id, scratchpad):
    @tool
    def inspect_task_tool(goal: str = "inspect") -> str:
        """Preview each CSV and list all Bronze STTM transformation rules."""
        sttm = pd.read_csv(sttm_path)
        return json.dumps({"files": {table_name(f): pd.read_csv(f, nrows=3).to_dict("records") for f in input_files},
                           "rules": sttm.head(60).to_dict("records")}, default=str)

    @tool
    def bronze_ingestion_tool(confirmation: str = "execute") -> str:
        """Executes Bronze ingestion for all files; writes *_bronze.parquet."""
        paths = apply_bronze_rules(input_files, sttm_path, run_id)
        scratchpad["bronze_output_paths"] = paths
        return json.dumps({"bronze_output_paths": paths})

    return inspect_task_tool, bronze_ingestion_tool


def run_bronze(input_files, sttm_bronze_path, run_id, task_description) -> dict:
    from pathlib import Path
    input_files = [Path(f) for f in input_files]
    scratchpad = {}
    insp, ing = make_bronze_tools(input_files, sttm_bronze_path, run_id, scratchpad)
    run_react_agent("bronze", run_id, SYSTEM_PROMPT, [insp, ing], task_description,
                    {"files": [str(f) for f in input_files], "sttm": sttm_bronze_path},
                    scratchpad, ["bronze_output_paths"], [(insp, {}), (ing, {})])
    return scratchpad
