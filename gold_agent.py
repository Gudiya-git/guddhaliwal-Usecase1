"""Agent 5 - Gold: join Silver tables and materialise analytics-ready aggregates."""
import json

import pandas as pd
from langchain_core.tools import tool

from agents.common import run_react_agent, table_name
from core.config import DIRS

SYSTEM_PROMPT = ("You are the Gold Agent. Materialise analytics tables from Silver Parquet using the "
                 "approved Gold STTM: join, rename, group-by and aggregate.")

AGG = {"sum": "sum", "avg": "mean", "count": "count", "max": "max", "min": "min"}


def _join_silver(silver_paths) -> pd.DataFrame:
    tables = {table_name(p): pd.read_parquet(p) for p in silver_paths}
    ordered = sorted(tables, key=lambda t: len(tables[t]), reverse=True)
    merged = tables[ordered[0]]
    for t in ordered[1:]:
        right = tables[t]
        keys = [c for c in merged.columns if c in right.columns and c.endswith("_id") and not c.startswith("pk_")]
        right = right.drop(columns=[c for c in right.columns if c.startswith("pk_")])
        if keys:
            merged = merged.merge(right, on=keys, how="left", suffixes=("", f"_{t}"))
    return merged


def apply_gold_rules(silver_paths, sttm_path) -> list:
    sttm = pd.read_csv(sttm_path)
    joined = _join_silver(silver_paths)
    outputs = []
    for target, rules in sttm.groupby("target_table", sort=False):
        work, keys, named = joined.copy(), [], {}
        for r in rules.itertuples():
            if r.role != "dimension":
                continue
            if r.aggregation == "month":
                work[r.target_column] = pd.to_datetime(work[r.source_column]).dt.to_period("M").astype(str)
                keys.append(r.target_column)
            else:
                work[r.target_column] = work[r.source_column]
                keys.append(r.target_column)
        for r in rules.itertuples():
            if r.role == "measure":
                named[r.target_column] = (r.source_column, AGG[r.aggregation])
        if keys:
            result = work.groupby(keys, dropna=False).agg(**named).reset_index()
        else:
            result = pd.DataFrame([{k: work[c].agg(a) for k, (c, a) in named.items()}])
        first_measure = next(iter(named), None)
        sort_by = keys[0] if keys and "month" in keys[0] else first_measure
        if sort_by:
            result = result.sort_values(sort_by, ascending="month" in sort_by).reset_index(drop=True)
        for c in result.columns:
            if pd.api.types.is_float_dtype(result[c]):
                result[c] = result[c].round(2)
        result.insert(0, "pk_gold_id", range(1, len(result) + 1))
        path = DIRS["gold"] / f"{target}.parquet"
        result.to_parquet(path, index=False)
        outputs.append(str(path))
    return outputs


def make_gold_tools(silver_paths, sttm_path, run_id, scratchpad):
    @tool
    def inspect_task_tool(goal: str = "inspect") -> str:
        """Preview Silver schemas and the Gold STTM rules."""
        schemas = {table_name(p): {c: str(t) for c, t in pd.read_parquet(p).dtypes.items()} for p in silver_paths}
        return json.dumps({"silver": schemas, "rules": pd.read_csv(sttm_path).to_dict("records")}, default=str)

    @tool
    def gold_ingestion_tool(confirmation: str = "execute") -> str:
        """Materialises every Gold table (join -> rename -> group-by/aggregate); writes one Parquet per table."""
        paths = apply_gold_rules(silver_paths, sttm_path)
        scratchpad["gold_output_paths"] = paths
        return json.dumps({"gold_output_paths": paths})

    return inspect_task_tool, gold_ingestion_tool


def run_gold(silver_paths, sttm_gold_path, business_intent, run_id, task_description) -> dict:
    scratchpad = {}
    insp, ing = make_gold_tools(silver_paths, sttm_gold_path, run_id, scratchpad)
    run_react_agent("gold", run_id, SYSTEM_PROMPT, [insp, ing],
                    f"{task_description}\nBusiness intent: {business_intent}",
                    {"silver": silver_paths, "sttm": sttm_gold_path},
                    scratchpad, ["gold_output_paths"], [(insp, {}), (ing, {})])
    return scratchpad
