"""Streamlit interactive UI for the LLM-Powered Customer Support Chatbot with Memory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import SupportChatbot
from src.guardrails import AI_DISCLOSURE_PREFIX

st.set_page_config(
    page_title="AI Customer Support Chatbot with Memory",
    page_icon="🤖",
    layout="wide",
)

if "chatbot" not in st.session_state:
    st.session_state.chatbot = SupportChatbot()
if "session_id" not in st.session_state:
    st.session_state.session_id = "S1001"

bot: SupportChatbot = st.session_state.chatbot

st.title("🤖 LLM-Powered Customer Support Chatbot with Memory")
st.info(f"**Ethical AI Notice:** {AI_DISCLOSURE_PREFIX} Do not share sensitive personal decisions or payment card numbers.")

with st.sidebar:
    st.header("Session Memory & Controls")
    new_sid = st.text_input("Active Session ID", value=st.session_state.session_id)
    if new_sid != st.session_state.session_id and new_sid.strip():
        st.session_state.session_id = new_sid.strip()
        st.rerun()

    if st.button("Clear Session Memory"):
        bot.memory.clear(st.session_state.session_id)
        st.success(f"Cleared memory for {st.session_state.session_id}")
        st.rerun()

    mem = bot.memory.load(st.session_state.session_id)
    st.markdown(f"**Memory Backend:** `{bot.memory.backend_name}`")
    st.markdown(f"**Turn Count:** `{len(mem.turns)}`")
    st.markdown(f"**Escalated:** `{mem.escalated}`")
    st.subheader("Tracked Entities")
    st.json(mem.entities or {"info": "No entities extracted yet"})
    st.subheader("Rolling Summary")
    st.caption(mem.summary or "Conversation has not started yet.")

tab_chat, tab_eda = st.tabs(["💬 Support Chat", "📊 Dataset EDA & Metrics"])

with tab_chat:
    for turn in mem.turns:
        with st.chat_message("user"):
            st.markdown(turn.user_query)
        with st.chat_message("assistant"):
            st.markdown(turn.llm_response)
            st.caption(
                f"Turn {turn.turn_id} | Intent: `{turn.intent}` | Confidence: `{turn.confidence_score}` | "
                f"Escalated: `{turn.escalated}` | Latency: `{turn.response_time_ms} ms` | KB: `{', '.join(turn.retrieved_doc_ids)}`"
            )

    prompt = st.chat_input("Ask about orders, shipping, returns, billing, account, or technical issues...")
    if prompt:
        resp = bot.handle_message(st.session_state.session_id, prompt)
        if resp.escalated:
            st.warning(f"Session escalated to human agent ({resp.escalation_reason}).")
        st.rerun()

with tab_eda:
    summary_file = ROOT_DIR / "reports" / "eda_summary.json"
    dataset_file = ROOT_DIR / "data" / "dataset_cleaned.csv"
    if summary_file.exists() and dataset_file.exists():
        eda = json.loads(summary_file.read_text(encoding="utf-8"))
        df = pd.read_csv(dataset_file)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Turns", eda["total_rows"])
        c2.metric("Unique Sessions", eda["unique_sessions"])
        c3.metric("Escalation Rate", f"{eda['escalation_rate_pct']}%")
        c4.metric("Mean CSAT", f"{eda['numeric_summary']['satisfaction_score']['mean']} / 5")

        st.subheader("Intent Breakdown")
        intent_df = pd.DataFrame(eda["by_intent"]).T
        st.dataframe(intent_df, use_container_width=True)

        st.subheader("Raw Cleaned Dataset Preview")
        st.dataframe(df.head(25), use_container_width=True)
    else:
        st.warning("Run EDA script first to populate reports/eda_summary.json.")
