"""Agent 1 - Data Profiler: understands structure and quality of the raw CSVs."""
import json
from datetime import datetime

import pandas as pd
from langchain_core.tools import tool

from agents.common import run_react_agent, snake, table_name
from core.config import DIRS

SYSTEM_PROMPT = (
    "You are the Data Profiler Agent. Analyse raw CSV files and produce a machine-readable "
    "profile of their structure and quality. Call inspect_files_tool first for a light preview, "
    "state your plan, then call profiler_tool for full statistics."
)


def _semantic(col: str, series: pd.Series) -> str:
    c = col.lower()
    if c.endswith("_id") or c == "id":
        return "identifier / key"
    if "date" in c or "time" in c:
        return "date"
    if any(k in c for k in ("amount", "price", "cost", "revenue", "total")):
        return "monetary value"
    if any(k in c for k in ("qty", "quantity", "count")):
        return "quantity"
    if "pct" in c or "percent" in c or "discount" in c:
        return "percentage"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric measure"
    return "descriptive text / category"


def _profile_df(df: pd.DataFrame) -> dict:
    cols = {}
    for col in df.columns:
        s = df[col]
        info = {"dtype": str(s.dtype), "null_count": int(s.isna().sum()),
                "null_pct": round(float(s.isna().mean() * 100), 2),
                "unique_count": int(s.nunique(dropna=True)),
                "sample_values": [str(v) for v in s.dropna().unique()[:3]],
                "semantic_meaning": _semantic(col, s)}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info.update(min=float(s.min()), max=float(s.max()), mean=round(float(s.mean()), 3))
        cols[col] = info
    return cols


def make_profiler_tools(files, run_id, scratchpad):
    """Tool factory: closures capture file paths, run_id and the shared scratchpad."""

    @tool
    def inspect_files_tool(goal: str = "preview files") -> str:
        """Lightweight CSV preview: shape, column names, dtypes and 3 sample values per column."""
        out = {}
        for f in files:
            df = pd.read_csv(f, nrows=200)
            out[table_name(f)] = {"columns": {c: {"dtype": str(df[c].dtype),
                                                  "samples": [str(v) for v in df[c].dropna().head(3)]}
                                              for c in df.columns}}
        return json.dumps(out)

    @tool
    def profiler_tool(goal: str = "profile files") -> str:
        """Full column statistics (nulls, uniques, min/max/mean), join keys and quality notes. Saves profile JSON."""
        profile = {"run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
                   "files": {}, "join_keys": [], "quality_notes": []}
        col_sets = {}
        for f in files:
            df = pd.read_csv(f)
            name = table_name(f)
            cols = _profile_df(df)
            dups = int(df.duplicated().sum())
            profile["files"][name] = {"path": str(f), "rows": len(df), "duplicate_rows": dups, "columns": cols}
            col_sets[name] = {c for c in df.columns if c.lower().endswith("_id")}
            if dups:
                profile["quality_notes"].append(f"{name}: {dups} fully duplicated rows")
            for c, i in cols.items():
                if i["null_pct"] >= 5:
                    profile["quality_notes"].append(f"{name}.{c}: {i['null_pct']}% nulls")
                if i["unique_count"] <= 1 and len(df) > 1:
                    profile["quality_notes"].append(f"{name}.{c}: low cardinality")
        names = list(col_sets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for k in sorted(col_sets[a] & col_sets[b]):
                    profile["join_keys"].append({"key": k, "tables": [a, b]})
        path = DIRS["profiles"] / f"profile_combined_{datetime.now():%Y%m%d}_{run_id[:8]}.json"
        path.write_text(json.dumps(profile, indent=2))
        scratchpad["profile_path"] = str(path)
        return json.dumps({"profile_path": str(path), "tables": names,
                           "join_keys": profile["join_keys"], "quality_notes": profile["quality_notes"][:10]})

    return inspect_files_tool, profiler_tool


def run_profiler(files, business_intent, run_id, task_description) -> dict:
    scratchpad = {}
    insp, prof = make_profiler_tools(files, run_id, scratchpad)
    run_react_agent("profiler", run_id, SYSTEM_PROMPT, [insp, prof],
                    f"{task_description}\nBusiness intent: {business_intent}",
                    {"files": [str(f) for f in files], "business_intent": business_intent},
                    scratchpad, ["profile_path"], [(insp, {}), (prof, {})])
    return scratchpad
