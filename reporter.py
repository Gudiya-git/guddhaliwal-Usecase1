"""Agent 6 - Reporter: answers the business question from Gold tables with DuckDB SQL + charts."""
import json
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
from langchain_core.tools import tool

from agents.common import run_react_agent
from core.config import DIRS
from core.memory import store_document

SYSTEM_PROMPT = (
    "You are the Reporter Agent. Answer the business question using the Gold tables. "
    "Call inspect_gold_tables_tool, then load_gold_data_tool to get exact table/column names, "
    "then run 3-5 ANSI SQL queries with execute_query_tool (retry once on SQL error). "
    "Finish with an executive summary: 4-6 sentences with concrete numbers and one recommendation.")


def make_reporter_tools(gold_paths, run_id, scratchpad):
    con = duckdb.connect(":memory:")
    scratchpad["query_results"] = []

    @tool
    def inspect_gold_tables_tool(goal: str = "preview gold") -> str:
        """Quick preview of the Gold tables: schema, row count and 3 sample rows."""
        return json.dumps({Path(p).stem: {"rows": len(pd.read_parquet(p)),
                                          "schema": {c: str(t) for c, t in pd.read_parquet(p).dtypes.items()},
                                          "sample": pd.read_parquet(p).head(3).to_dict("records")}
                           for p in gold_paths}, default=str)

    @tool
    def load_gold_data_tool(goal: str = "load gold") -> str:
        """Registers each Gold Parquet as an in-memory DuckDB table and returns the catalog."""
        catalog = {}
        for p in gold_paths:
            name = Path(p).stem
            con.register(name, pd.read_parquet(p))
            df = con.execute(f"SELECT * FROM {name}").df()
            catalog[name] = {"rows": len(df), "columns": {c: str(t) for c, t in df.dtypes.items()}}
        return json.dumps(catalog)

    @tool
    def execute_query_tool(sql: str) -> str:
        """Runs one ANSI SQL query in DuckDB against the registered Gold tables and returns rows as JSON."""
        try:
            df = con.execute(sql).df()
        except Exception as exc:  # let the agent see the error and retry
            return json.dumps({"error": str(exc)})
        scratchpad["query_results"].append({"sql": sql, "columns": list(df.columns),
                                            "rows": df.head(50).to_dict("records")})
        return json.dumps({"columns": list(df.columns), "rows": df.head(20).to_dict("records")}, default=str)

    return inspect_gold_tables_tool, load_gold_data_tool, execute_query_tool


def _offline_queries(gold_paths):
    qs = []
    for p in gold_paths:
        t = Path(p).stem
        df = pd.read_parquet(p)
        measure = next((c for c in df.columns if c.startswith("total_")), None)
        if measure:
            order = "1" if "monthly" in t else f"{measure} DESC"
            qs.append(f"SELECT * EXCLUDE (pk_gold_id) FROM {t} ORDER BY {order} LIMIT 15")
    return qs


def _chart_html(res, title):
    df = pd.DataFrame(res["rows"])
    if df.empty or len(df.columns) < 2:
        return ""
    x = df.columns[0]
    y = next((c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])), None)
    if y is None:
        return ""
    if "month" in x:
        fig = px.line(df, x=x, y=y, markers=True, title=title)
    elif len(df) <= 6 and df[y].min() >= 0:
        fig = px.pie(df, names=x, values=y, title=title)
    else:
        fig = px.bar(df, x=x, y=y, title=title)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def _heuristic_summary(results):
    lines = []
    for r in results:
        df = pd.DataFrame(r["rows"])
        if df.empty:
            continue
        label, num = df.columns[0], next((c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])), None)
        if num is None or "month" in label:
            if "month" in label and num:
                best = df.loc[df[num].idxmax()]
                lines.append(f"Peak month by {num} was {best[label]} ({best[num]:,.2f}).")
            continue
        top = df.loc[df[num].idxmax()]
        share = top[num] / df[num].sum() * 100 if df[num].sum() else 0
        lines.append(f"By {label}, '{top[label]}' leads on {num} with {top[num]:,.2f} ({share:.0f}% of the shown total).")
    return " ".join(lines) or "No insights could be generated from the Gold tables."


def run_reporter(gold_paths, business_intent, run_id, task_description) -> dict:
    scratchpad = {}
    insp, load, query = make_reporter_tools(gold_paths, run_id, scratchpad)
    offline = [(insp, {}), (load, {})] + [(query, {"sql": q}) for q in _offline_queries(gold_paths)]
    final = run_react_agent("reporter", run_id, SYSTEM_PROMPT, [insp, load, query],
                            f"{task_description}\nBusiness question: {business_intent}",
                            {"gold": gold_paths, "business_intent": business_intent},
                            scratchpad, ["query_results"], offline)
    results = scratchpad["query_results"]
    if not results:  # LLM produced no successful query -> deterministic queries
        _, load2, query2 = make_reporter_tools(gold_paths, run_id, scratchpad)
        load2.invoke({})
        for q in _offline_queries(gold_paths):
            query2.invoke({"sql": q})
        results = scratchpad["query_results"]
    summary = final if (final and len(final) > 80 and "offline mode" not in final) else _heuristic_summary(results)
    charts = "".join(f"<div class='card'>{_chart_html(r, r['sql'][:70])}</div>" for r in results)
    sql_block = "".join(f"<pre>{r['sql']}</pre>" for r in results)
    html = f"""<html><head><meta charset='utf-8'><style>
    body{{font-family:Segoe UI,Arial;margin:30px;color:#222;background:#fff}} h1{{color:#26890D}}
    .card{{border:1px solid #ddd;border-radius:8px;padding:8px;margin:12px 0}}
    pre{{background:#f4f4f4;padding:8px;border-radius:6px;font-size:12px}}</style></head><body>
    <h1>Retail Sales - Executive Report</h1>
    <p><b>Business question:</b> {business_intent}</p>
    <p><b>Run:</b> {run_id} &nbsp; <b>Generated:</b> {datetime.now():%Y-%m-%d %H:%M}</p>
    <h2>Executive summary</h2><p>{summary}</p><h2>Charts</h2>{charts}
    <h2>SQL used</h2>{sql_block}</body></html>"""
    path = DIRS["reports"] / f"report_{run_id[:8]}.html"
    path.write_text(html, encoding="utf-8")
    (DIRS["reports"] / f"report_{run_id[:8]}.json").write_text(
        json.dumps({"summary": summary, "queries": results}, indent=2, default=str))
    store_document(run_id, "report", summary, {"path": str(path)})
    return {"report_path": str(path), "report_summary": summary}
