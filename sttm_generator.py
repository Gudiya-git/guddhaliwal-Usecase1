"""Agent 2 - STTM (source-to-target mapping) generator for Bronze, Silver and Gold."""
import json
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.common import run_react_agent, snake, table_name
from core.config import DIRS

SYSTEM_PROMPT = (
    "You are the STTM Agent. You design the transformation recipe (source -> target column "
    "mappings with transformation logic) for ONE layer at a time. Call inspect_context_tool, "
    "state your plan, then call the generator tool for the requested layer only.")

DATE_HINTS = ("date", "time", "_dt")
QTY_HINTS = ("qty", "quantity", "count", "units")


def _is_text(s):
    return not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s)


def _numeric_ratio(s):
    cleaned = pd.to_numeric(s.dropna().astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
    return cleaned.notna().mean() if len(cleaned) else 0


def _date_ratio(s):
    return pd.to_datetime(s.dropna().astype(str), format="mixed", errors="coerce").notna().mean() if s.notna().any() else 0


# ---------------------------------------------------------------- Bronze
def build_bronze_sttm(profile_path: str) -> pd.DataFrame:
    profile = json.loads(Path(profile_path).read_text())
    rows = []
    for name, meta in profile["files"].items():
        for col, info in meta["columns"].items():
            rows.append({"source_file": Path(meta["path"]).name, "source_column": col,
                         "target_table": f"{name}_bronze", "target_column": snake(col),
                         "data_type": info["dtype"], "transformation_logic": "copy as-is (snake_case column name)"})
        for audit, logic in (("_source_file", "constant: source file name"),
                             ("_run_id", "constant: pipeline run_id"),
                             ("_ingested_at", "current timestamp")):
            rows.append({"source_file": Path(meta["path"]).name, "source_column": "<system>",
                         "target_table": f"{name}_bronze", "target_column": audit,
                         "data_type": "string", "transformation_logic": logic})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Silver
def build_silver_sttm(bronze_paths) -> pd.DataFrame:
    rows = []
    for p in bronze_paths:
        df, tbl = pd.read_parquet(p), table_name(p)
        id_cols = [c for c in df.columns if c.endswith("_id") and not c.startswith("pk_")]
        key = f"{tbl}_id" if f"{tbl}_id" in df.columns else (id_cols[0] if id_cols else None)
        for col in df.columns:
            if col.startswith("_"):
                continue  # audit columns stay in Bronze
            s, lower = df[col], col.lower()
            target_type, nulls, text, logic = "string", "fill:Unknown", "strip", ""
            if col in id_cols:
                target_type, nulls, text = "string", "drop_row", "strip_upper"
                logic = "trim + upper-case identifier; drop rows with missing id"
            elif any(h in lower for h in DATE_HINTS) and _date_ratio(s) > 0.8:
                target_type, nulls, text = "datetime", "drop_row", "none"
                logic = "standardise mixed date formats to YYYY-MM-DD; drop unparseable"
            elif pd.api.types.is_numeric_dtype(s) or (_is_text(s) and _numeric_ratio(s) > 0.8):
                is_qty = any(h in lower for h in QTY_HINTS)
                target_type = "int" if is_qty else "float"
                nulls, text = ("fill:median" if is_qty or "pct" in lower or "discount" in lower else "fill:median"), "none"
                logic = "strip currency symbols/commas, cast to number, fill nulls with median"
            else:
                target_type, nulls, text = "string", "fill:Unknown", "strip_title"
                logic = "trim whitespace, Title Case, nulls -> 'Unknown'"
            rows.append({"source_table": f"{tbl}_bronze", "source_column": col, "target_table": f"{tbl}_silver",
                         "target_column": col, "target_type": target_type, "null_handling": nulls,
                         "text_normalization": text, "dedupe_key": "Y" if col == key else "N",
                         "transformation_logic": logic})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Gold
def build_gold_sttm(silver_paths, business_intent: str = "") -> pd.DataFrame:
    tables = {table_name(p): pd.read_parquet(p) for p in silver_paths}
    fact = max(tables, key=lambda t: len(tables[t]))
    f = tables[fact]
    fact_id = next((c for c in f.columns if c.endswith("_id") and not c.startswith("pk_") and f[c].is_unique), None)
    date_col = next((c for c in f.columns if pd.api.types.is_datetime64_any_dtype(f[c])), None)
    measures = []
    for c in f.columns:
        if c.startswith("pk_") or c.endswith("_id") or not pd.api.types.is_numeric_dtype(f[c]):
            continue
        lc = c.lower()
        if any(k in lc for k in ("pct", "price", "rate")):
            measures.append((c, "avg"))
        else:
            measures.append((c, "sum"))
    money = ("amount", "revenue", "sales")
    measures.sort(key=lambda m: 0 if any(k in m[0].lower() for k in money) else 1)  # revenue first
    measures.sort(key=lambda m: 0 if any(k in m[0].lower() for k in ('amount', 'revenue', 'sales')) else 1)
    dims = []  # (table, column)
    for t, df in tables.items():
        if t == fact:
            continue
        for c in df.columns:
            if (not c.startswith("pk_") and not c.endswith("_id") and _is_text(df[c])
                    and 1 < df[c].nunique() <= 25):
                dims.append((t, c))
    rows = []

    def add(target, src_table, src_col, tgt_col, role, agg):
        rows.append({"target_table": target, "source_table": src_table, "source_column": src_col,
                     "target_column": tgt_col, "role": role, "aggregation": agg})

    def add_measures(target):
        for c, agg in measures:
            add(target, fact, c, f"{agg}_{c}" if agg != "sum" else (c if c.startswith("total_") else f"total_{c}"), "measure", agg)
        if fact_id:
            add(target, fact, fact_id, "transaction_count", "measure", "count")

    for t, c in dims[:4]:
        target = f"gold_sales_by_{c}"
        add(target, t, c, c, "dimension", "group_by")
        add_measures(target)
    if date_col:
        add("gold_sales_monthly", fact, date_col, "sales_month", "dimension", "month")
        add_measures("gold_sales_monthly")
    if not rows:  # single-table fallback
        add("gold_summary", fact, fact_id or f.columns[0], "records", "measure", "count")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tool factory
def make_sttm_tools(layer, run_id, source_paths, business_intent, scratchpad):
    out_path = DIRS["sttm"] / f"sttm_{layer}_{run_id[:8]}.csv"
    key = f"sttm_{layer}_path"

    @tool
    def inspect_context_tool(goal: str = "inspect source context") -> str:
        """Preview the source context (profile JSON or Parquet schemas) for the requested layer."""
        if layer == "bronze":
            prof = json.loads(Path(source_paths[0]).read_text())
            return json.dumps({n: list(m["columns"]) for n, m in prof["files"].items()})
        return json.dumps({table_name(p): {c: str(t) for c, t in pd.read_parquet(p).dtypes.items()}
                           for p in source_paths})

    def _save(df):
        df.to_csv(out_path, index=False)
        scratchpad[key] = str(out_path)
        return json.dumps({key: str(out_path), "rows": len(df)})

    @tool
    def generate_bronze_sttm_tool(goal: str = "generate bronze sttm") -> str:
        """Generates the Bronze STTM (raw column -> bronze column) from the profile."""
        return _save(build_bronze_sttm(source_paths[0]))

    @tool
    def generate_silver_sttm_tool(goal: str = "generate silver sttm") -> str:
        """Generates the Silver STTM - null handling, deduplication, type casting, text normalisation."""
        return _save(build_silver_sttm(source_paths))

    @tool
    def generate_gold_sttm_tool(goal: str = "generate gold sttm") -> str:
        """Generates the Gold STTM - join rules across Silver tables, group-bys and aggregations."""
        return _save(build_gold_sttm(source_paths, business_intent))

    gen = {"bronze": generate_bronze_sttm_tool, "silver": generate_silver_sttm_tool,
           "gold": generate_gold_sttm_tool}[layer]
    return inspect_context_tool, gen


def run_sttm_agent(layer, source_paths, business_intent, run_id, task_description) -> dict:
    scratchpad = {}
    insp, gen = make_sttm_tools(layer, run_id, source_paths, business_intent, scratchpad)
    run_react_agent("sttm_" + layer, run_id, SYSTEM_PROMPT, [insp, gen],
                    f"{task_description}\nGenerate the {layer.upper()} STTM only.\nBusiness intent: {business_intent}",
                    {"layer": layer, "sources": [str(p) for p in source_paths]},
                    scratchpad, [f"sttm_{layer}_path"], [(insp, {}), (gen, {})])
    return scratchpad
