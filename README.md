# Retail Medallion Pipeline - Accelerate with AI (Engineering Lab)

Agentic workflow that turns messy retail CSVs into an executive report using a **Medallion architecture**
(Bronze -> Silver -> Gold) with human approval of every source-to-target mapping (STTM).

## Architecture
Orchestrator (plain Python) owns `run_id`, `PipelineState`, human-in-the-loop gates, error handling and audit logging.
A Supervisor (LLM ReAct agent) decides which of the 6 agents to call inside each phase.

| Phase | Work | Human gate |
|---|---|---|
| 1 | Profiler Agent -> `profile_combined_*.json`; STTM Agent -> Bronze STTM | approve Bronze STTM |
| 2 | Bronze Agent (CSV -> Parquet); STTM Agent -> Silver STTM | approve Silver STTM |
| 3 | Silver Agent (nulls, dedupe, types, dates, text); STTM Agent -> Gold STTM | approve Gold STTM |
| 4 | Gold Agent (join + aggregate); Reporter Agent (DuckDB SQL + Plotly) -> HTML report | done |

Design patterns: tool factory + closures (LLM never types file paths), scratchpad (within a phase),
PipelineState (between phases), ReAct loop (THINK-INSPECT-PLAN-ACT-VERIFY), AgentTrace + AuditLogger observability.

```
agents/  orchestrator, profiler, sttm_generator, bronze_agent, silver_agent, gold_agent, reporter, common
core/    config, audit, observability, memory
data/    sample/ (input) + bronze, silver, gold, sttm, profiles, reports, traces, audit (generated)
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GROQ_API_KEY or GOOGLE_API_KEY, set LLM_PROVIDER
python generate_sample_data.py                         # creates messy sales/products/stores CSVs
streamlit run streamlit_app.py
```
`LLM_PROVIDER=offline` (or no key) runs every agent's tools in a fixed order - no LLM needed.
If an LLM skips a required tool, the agent runner falls back to calling it directly.

Headless test: `python -m tests.test_pipeline`

## Outputs
- `data/sttm/sttm_{bronze,silver,gold}_*.csv` - reviewed mappings
- `data/{bronze,silver,gold}/*.parquet` - layer data (`pk_*_silver_id`, `pk_gold_id` as first column)
- `data/reports/report_*.html` - executive report with charts
- `data/traces/` and `data/audit/` - agent reasoning and audit trail
