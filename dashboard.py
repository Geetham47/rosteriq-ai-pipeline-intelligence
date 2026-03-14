#!/usr/bin/env python3
import json
import time
from datetime import datetime
import urllib.parse
import pandas as pd
import streamlit as st
import plotly.express as px
import requests

from data_analysis import (
    load_data,
    pipeline_summary,
    stage_failures,
    org_failures,
    market_success,
    correlate_pipeline_market
)

# ────────────────────────────────────────
# Page config & header
# ────────────────────────────────────────
st.set_page_config(
    page_title="RosterIQ AI Pipeline Monitor",
    page_icon="🧠",
    layout="wide"
)

st.markdown("# 🧠 RosterIQ – AI Pipeline Intelligence System")
st.caption(
    "Monitoring and diagnostics for healthcare roster pipelines — "
    "detect failures, find root causes, suggest fixes"
)
st.info("🤖 AI Agent: Monitoring pipelines and generating diagnostics in real time")
st.markdown("---")

# ────────────────────────────────────────
# Simple Q&A memory (file-based, last 120 entries)
# ────────────────────────────────────────
MEMORY_FILE = "ai_memory.json"

def load_memory():
    try:
        with open(MEMORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []

def save_memory(question, answer):
    if not question.strip() or not answer.strip():
        return
    mem = load_memory()
    mem.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer[:1200]
    })
    mem = mem[-120:]  # keep only most recent
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(mem, f, indent=2)
    except Exception:
        pass

def load_semantic_memory():
    try:
        with open("semantic_memory.json", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def load_procedural_memory():
    try:
        with open("procedural_memory.json", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

# ────────────────────────────────────────
# Diagnostics helpers
# ────────────────────────────────────────
def run_pipeline_diagnostics(stage_fail, org_fail, stalled_df):
    report = {}
    if stage_fail:
        worst = max(stage_fail, key=stage_fail.get)
        report.update({
            "most_failing_stage": worst,
            "stage_failure_count": stage_fail[worst]
        })
    if org_fail:
        worst = max(org_fail, key=org_fail.get)
        report.update({
            "top_failing_org": worst,
            "org_failure_count": org_fail[worst]
        })
    report["stalled_pipelines"] = len(stalled_df)
    return report


def detect_root_cause(diagnostics):
    stage = diagnostics.get("most_failing_stage", "")
    causes = {
        "MAP":        "Mapping transformation errors",
        "VALIDATION": "Validation rule failures",
        "INGEST":     "File ingestion issues"
    }
    return causes.get(stage, "Unknown cause")


def generate_fix_recommendation(diagnostics):
    stage = diagnostics.get("most_failing_stage", "")
    recommendations = {
        "MAP": {
            "Fix": "Review mapping configuration between provider fields",
            "Action": "Validate schema mapping for provider_id and address",
            "Expected Improvement": "Failure reduction ~35%",
            "Confidence": "82%"
        },
        "VALIDATION": {
            "Fix": "Adjust strict validation rules",
            "Action": "Check null handling and field format validation",
            "Expected Improvement": "Failure reduction ~25%",
            "Confidence": "75%"
        },
        "INGEST": {
            "Fix": "Verify CSV schema and encoding",
            "Action": "Ensure ingestion format matches pipeline expectations",
            "Expected Improvement": "Failure reduction ~20%",
            "Confidence": "70%"
        }
    }
    return recommendations.get(stage, {
        "Fix": "Manual investigation required",
        "Action": "No automatic recommendation",
        "Expected Improvement": "Unknown",
        "Confidence": "Low"
    })


def generate_ai_report(summary, diagnostics):
    fail_rate = 0.0
    if summary.get("total_records", 0) > 0:
        fail_rate = round(summary["failures"] / summary["total_records"] * 100, 2)

    return {
        "total_records": summary.get("total_records", 0),
        "failures": summary.get("failures", 0),
        "stalled": summary.get("stalled", 0),
        "failure_rate_percent": fail_rate,
        "most_failing_stage": diagnostics.get("most_failing_stage"),
        "top_failing_org": diagnostics.get("top_failing_org"),
        "root_cause": detect_root_cause(diagnostics)
    }

# ────────────────────────────────────────
# Sidebar controls
# ────────────────────────────────────────
with st.sidebar:
    st.header("Controls")
    if st.button("↻ Refresh Dashboard"):
        st.rerun()

    auto_refresh = st.checkbox("Auto-refresh every 30s", value=False)
    if auto_refresh:
        now = time.time()
        if "last_refresh" not in st.session_state:
            st.session_state.last_refresh = now
        if now - st.session_state.last_refresh > 30:
            st.session_state.last_refresh = now
            st.rerun()

# ────────────────────────────────────────
# Load & compute data (cached)
# ────────────────────────────────────────
@st.cache_data(ttl=60)
def load_and_compute():
    pipe_df, mkt_df = load_data()

    summary       = pipeline_summary(pipe_df)
    stage_fail    = stage_failures(pipe_df)
    org_fail      = org_failures(pipe_df)
    market_perf   = market_success(mkt_df)
    correlation   = correlate_pipeline_market(pipe_df, mkt_df)

    fails_df = pd.DataFrame()
    if "fail_rec_cnt" in pipe_df.columns:
        fails_df = pipe_df[pipe_df["fail_rec_cnt"] > 0].copy()

    stalled_df = pd.DataFrame()
    if "is_stuck" in pipe_df.columns:
        stalled_df = pipe_df[pipe_df["is_stuck"] == 1].copy()

    return (pipe_df, mkt_df, summary, stage_fail, org_fail,
            market_perf, correlation, fails_df, stalled_df)


pipe_df, mkt_df, summary, stage_fail, org_fail, market_perf, correlation, fails_df, stalled_df = load_and_compute()

diagnostics = run_pipeline_diagnostics(stage_fail, org_fail, stalled_df)
ai_report   = generate_ai_report(summary, diagnostics)
fix_rec     = generate_fix_recommendation(diagnostics)

# ────────────────────────────────────────
# Main diagnostics view
# ────────────────────────────────────────
st.subheader("AI Diagnostics & Recommendations")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Diagnostics**")
    st.json(ai_report)

with col_right:
    st.markdown("**Recommended Fix**")
    st.json(fix_rec)

st.markdown("---")

# ────────────────────────────────────────
# KPI cards
# ────────────────────────────────────────
st.subheader("Pipeline Health Overview")
cols = st.columns(4)

cols[0].metric("Total Records", summary.get("total_records", 0))
cols[1].metric("Failures",      summary.get("failures", 0))
cols[2].metric("Stalled",       summary.get("stalled", 0))

health_score = "—"
if summary.get("total_records", 0) > 0:
    fail_ratio = summary["failures"] / summary["total_records"]
    health_pct = round(100 * (1 - fail_ratio), 1)
    color_emoji = "🟢" if health_pct > 95 else "🟡" if health_pct > 80 else "🔴"
    health_score = f"{health_pct}% {color_emoji}"

cols[3].metric("Health", health_score)

st.markdown("---")

# ────────────────────────────────────────
# Tabs
# ────────────────────────────────────────
tabs = st.tabs([
    "📊 Overview", "❌ Failures", "⏳ Stalled",
    "🌎 Market",   "👥 People",   "🤖 AI Assistant", "🔎 Web"
])

tab_overview, tab_fail, tab_stall, tab_market, tab_people, tab_ai, tab_web = tabs

with tab_overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Failures by Stage")
        if stage_fail:
            df = pd.DataFrame(list(stage_fail.items()), columns=["Stage", "Count"])
            fig = px.bar(df, x="Stage", y="Count", color="Count")
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top Failing Organizations")
        if org_fail:
            df = pd.DataFrame(list(org_fail.items()), columns=["Org", "Count"])
            fig = px.bar(df, x="Count", y="Org", orientation="h")
            st.plotly_chart(fig, use_container_width=True)

with tab_fail:
    st.subheader("Failed Records")
    if fails_df.empty:
        st.success("No failed records at the moment")
    else:
        st.dataframe(fails_df, use_container_width=True)

with tab_stall:
    st.subheader("Stalled Pipelines")
    if stalled_df.empty:
        st.success("No stalled pipelines")
    else:
        st.dataframe(stalled_df, use_container_width=True)

with tab_market:
    st.subheader("Market Success Rates")
    if market_perf:
        df = pd.DataFrame(list(market_perf.items()), columns=["Market", "Success"])
        fig = px.bar(df, x="Market", y="Success", color="Success")
        st.plotly_chart(fig, use_container_width=True)

with tab_people:
    st.subheader("People by Place")
    if "place" not in pipe_df.columns:
        st.info("Place information not available in dataset")
    else:
        df_place = pipe_df["place"].value_counts().reset_index()
        df_place.columns = ["Place", "Count"]
        fig = px.pie(df_place, names="Place", values="Count")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Occupation by Place")

    if "place" in pipe_df.columns and "occupation" in pipe_df.columns:
        places = ["All"] + sorted(pipe_df["place"].dropna().unique().tolist())
        selected_place = st.selectbox("Select Place", places, index=0)

        filtered = pipe_df if selected_place == "All" else pipe_df[pipe_df["place"] == selected_place]

        if filtered.empty:
            st.info("No records for selected place")
        else:
            occ = filtered["occupation"].value_counts().reset_index()
            occ.columns = ["Occupation", "Count"]
            fig_occ = px.pie(occ, names="Occupation", values="Count")
            st.plotly_chart(fig_occ, use_container_width=True)
    else:
        st.info("Occupation or place data missing")

with tab_ai:
    st.subheader("Ask AI about the pipeline")
    question = st.text_area("Your question", height=110, key="ai_question")

    if st.button("Send →", type="primary"):
        if question.strip():
            semantic = load_semantic_memory()
            proc     = load_procedural_memory()
            ctx = {
                "summary": summary,
                "stage_failures": stage_fail,
                "org_failures": org_fail,
                "diagnostics": diagnostics,
                "procedures": proc
            }

            prompt = f"""You are an expert healthcare pipeline AI.

Knowledge base:
{json.dumps(semantic, indent=2)}

Current operational data:
{json.dumps(ctx, indent=2)}

User question:
{question}"""

            try:
                resp = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "llama3", "prompt": prompt, "stream": False},
                    timeout=90
                )
                resp.raise_for_status()
                answer = resp.json().get("response", "— no response —")
                st.markdown(answer)
                save_memory(question, answer)
            except Exception as e:
                st.error(f"Ollama connection failed\n({str(e)})\n\nMake sure Ollama is running (`ollama serve`)")

    st.subheader("Conversation History")
    history = load_memory()
    if history:
        df_hist = pd.DataFrame(history[::-1])
        st.dataframe(df_hist[["time", "question", "answer"]], use_container_width=True, hide_index=True)

    with st.expander("Semantic Knowledge Base (debug)"):
        st.json(load_semantic_memory())

with tab_web:
    st.subheader("Quick External Search")
    term = st.text_input("Search term")
    if term.strip():
        encoded = urllib.parse.quote(term)
        cols = st.columns(3)
        cols[0].markdown(f"[Google](https://google.com/search?q={encoded})")
        cols[1].markdown(f"[Stack Overflow](https://stackoverflow.com/search?q={encoded})")
        cols[2].markdown(f"[GitHub](https://github.com/search?q={encoded})")

# ────────────────────────────────────────
# Footer
# ────────────────────────────────────────
st.markdown("---")
st.caption(
    f"Pipeline records: {len(pipe_df):,} • "
    f"Last refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
)