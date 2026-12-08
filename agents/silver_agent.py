"""Agent 4 - Silver: cleanse Bronze data using the approved Silver STTM."""
import json

import pandas as pd
from langchain_core.tools import tool

from agents.common import run_react_agent, table_name
from core.config import DIRS

SYSTEM_PROMPT = ("You are the Silver Agent. Cleanse Bronze Parquet data using the approved Silver STTM: "
                 "null handling, de-duplication, type casting, date standardisation, text normalisation.")


def _to_number(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def cleanse_table(df: pd.DataFrame, rules: pd.DataFrame, tbl: str) -> pd.DataFrame:
    out = pd.DataFrame()
    for r in rules.itertuples():
        if r.source_column not in df.columns:
            continue
        s = df[r.source_column]
        if r.target_type == "datetime":
            s = pd.to_datetime(s.astype("string"), format="mixed", errors="coerce")
        elif r.target_type in ("int", "float"):
            s = _to_number(s)
        else:
            s = s.astype("string")
            if "strip" in r.text_normalization:
                s = s.str.strip()
            if r.text_normalization == "strip_title":
                s = s.str.title()
            elif r.text_normalization == "strip_upper":
                s = s.str.upper()
            elif r.text_normalization == "strip_lower":
                s = s.str.lower()
        out[r.target_column] = s
    # de-duplicate on the key(s) flagged in the STTM (else on whole row)
    keys = [r.target_column for r in rules.itertuples() if r.dedupe_key == "Y" and r.target_column in out]
    out = out.drop_duplicates(subset=keys or None, keep="first")
    # null handling
    for r in rules.itertuples():
        c, rule = r.target_column, str(r.null_handling)
        if c not in out:
            continue
        if rule == "drop_row":
            out = out[out[c].notna() & (out[c].astype("string") != "")]
        elif rule.startswith("fill:"):
            how = rule.split(":", 1)[1]
            if how == "median":
                out[c] = out[c].fillna(out[c].median())
            elif how == "mean":
                out[c] = out[c].fillna(out[c].mean())
            elif how == "mode":
                m = out[c].mode()
                out[c] = out[c].fillna(m.iloc[0] if len(m) else "Unknown")
            else:
                out[c] = out[c].fillna(how)
    for r in rules.itertuples():  # final type enforcement after fills
        if r.target_column in out and r.target_type == "int":
            out[r.target_column] = out[r.target_column].round().astype("Int64")
        elif r.target_column in out and r.target_type == "float":
            out[r.target_column] = out[r.target_column].astype("float64")
    out = out.reset_index(drop=True)
    out.insert(0, f"pk_{tbl}_silver_id", range(1, len(out) + 1))
    return out


def apply_silver_rules(bronze_paths, sttm_path) -> list:
    sttm = pd.read_csv(sttm_path, keep_default_na=False)
    outputs = []
    for p in bronze_paths:
        tbl = table_name(p)
        rules = sttm[sttm["source_table"] == f"{tbl}_bronze"]
        out = cleanse_table(pd.read_parquet(p), rules, tbl)
        path = DIRS["silver"] / f"{tbl}_silver.parquet"
        out.to_parquet(path, index=False)
        outputs.append(str(path))
    return outputs


def make_silver_tools(bronze_paths, sttm_path, run_id, scratchpad):
    @tool
    def inspect_task_tool(goal: str = "inspect") -> str:
        """Preview Bronze schemas (dtypes, null counts, samples) and list Silver cleansing rules."""
        info = {}
        for p in bronze_paths:
            df = pd.read_parquet(p)
            info[table_name(p)] = {c: {"dtype": str(df[c].dtype), "nulls": int(df[c].isna().sum()),
                                       "samples": [str(v) for v in df[c].dropna().head(3)]} for c in df.columns}
        rules = pd.read_csv(sttm_path).head(60).to_dict("records")
        return json.dumps({"bronze": info, "rules": rules}, default=str)

    @tool
    def silver_ingestion_tool(confirmation: str = "execute") -> str:
        """Cleanses all Bronze tables per the approved STTM; writes *_silver.parquet."""
        paths = apply_silver_rules(bronze_paths, sttm_path)
        scratchpad["silver_output_paths"] = paths
        return json.dumps({"silver_output_paths": paths})

    return inspect_task_tool, silver_ingestion_tool


def run_silver(bronze_paths, sttm_silver_path, run_id, task_description) -> dict:
    scratchpad = {}
    insp, ing = make_silver_tools(bronze_paths, sttm_silver_path, run_id, scratchpad)
    run_react_agent("silver", run_id, SYSTEM_PROMPT, [insp, ing], task_description,
                    {"bronze": bronze_paths, "sttm": sttm_silver_path},
                    scratchpad, ["silver_output_paths"], [(insp, {}), (ing, {})])
    return scratchpad
