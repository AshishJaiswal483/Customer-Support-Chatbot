# Project Report: LLM-Powered Customer Support Chatbot with Memory

**Programme:** HCLTech Career Shaper Programme — III Year Industry Project (2025–26)  
**Project Number:** 73  
**Domain:** LLM / Python  
**Difficulty Level:** Advanced  
**Duration:** 4 Weeks (Individual Project)

---

## Table of Contents
1. Executive Summary & Business Objective
2. Problem Statement & Domain Background
3. Dataset Description, Cleaning & Data Dictionary
4. Exploratory Data Analysis (EDA) & Statistical Findings
5. System Architecture & Multi-Turn Memory Design
6. Intent Routing, RAG Knowledge Base & Escalation Engine
7. Ethical AI, Content Filtering & DPDP Act 2023 Compliance
8. Implementation, Testing & Validation Results
9. Challenges, Limitations & Future Scope
10. Appendix: 1–2 Minute Expo Demo Script & AI Tool Disclosure

---

## 1. Executive Summary & Business Objective

Modern digital commerce and SaaS platforms handle thousands of concurrent customer support conversations spanning order tracking, returns, billing disputes, account recovery, and technical diagnostics. Traditional rule-based chatbots operate in a stateless manner—treating each turn in isolation—which forces customers to repeat order IDs, product details, and issue history across turns.

The objective of **Project No. 73** is to design, implement, and empirically validate an **LLM-Powered Customer Support Chatbot with Memory** that:
- Maintains persistent **multi-turn conversation memory** (windowed history, entity tracking, and rolling session summaries) across turns in Redis or SQLite.
- Classifies queries across **7 operational intents** (`account`, `billing`, `complaint`, `product_info`, `returns`, `shipping`, `technical`).
- Grounds responses in a **Retrieval-Augmented Generation (RAG)** knowledge base covering **10 product categories** to minimize hallucinations.
- Applies **multi-signal escalation logic** (low confidence `< 0.65`, explicit human handoff requests, repeated complaints, and safety triggers) to hand off complex cases cleanly with full context.
- Enforces **ethical AI guardrails**, including upfront AI identity disclosure, harmful content blocking, refusal of sensitive personal decisions, and automated PII redaction compliant with India's **Digital Personal Data Protection (DPDP) Act, 2023**.

---

## 2. Problem Statement & Domain Background

### 2.1 The Context Loss Problem in Customer Support
When a customer initiates a support session (e.g., reporting a defective router under order `ORD-48291`) and follows up two turns later with *"How long does a replacement take?"*, a stateless bot loses both the product context (`Networking & Routers`) and the active order reference. Across the provided 500-turn support log (`data/dataset.csv`), conversations span **1 to 10 turns** (mean `5.466` turns), making short-term and entity memory essential for coherent resolution.

### 2.2 Baseline Performance Gaps
Analysis of the baseline dataset reveals actionable operational challenges:
- **Overall CSAT is moderate (`3.096 / 5.0`)**, with `billing` interactions scoring the lowest (`2.7647`) and `account` scoring the highest (`3.4603`).
- **Response latency averages `2,551.99 ms`** with a 95th percentile (`P95`) of `4,594.05 ms` and a maximum of `4,998 ms`, indicating heavy tail latency in unoptimized pipelines.
- **Escalations (`7.0%` overall, `35 / 500` turns)** occur disproportionately in `product_info` (`9.59%`), `billing` (`8.24%`), and `returns` (`7.94%`), as well as at Turn 1 (`13.21%`), Turn 5 (`14.29%`), and Turn 10 (`10.87%`).

---

## 3. Dataset Description, Cleaning & Data Dictionary

### 3.1 Baseline Dataset Audit (`data/dataset.csv`)
The baseline dataset contains **500 rows** across **7 columns** and **402 unique `session_id` values** (`S0002` through `S0999`). Automated auditing (`scripts/process_and_eda.mjs`) verified:
- **Missing values:** `0` missing/null entries across all 7 columns.
- **Type & range validity:** `0` out-of-range values (`turn_id` in `[1, 10]`, `confidence_score` in `[0.601, 0.998]`, `escalated` in `{0, 1}`, `satisfaction_score` in `[1, 5]`, `response_time_ms` in `[200, 4998]`).
- **Duplicate key check:** Identified **13 duplicate `(session_id, turn_id)` pairs** (for example `S0826::3`, `S0004::3`, `S0790::4`, `S0811::4`, `S0968::8`). These represent multi-session ID reuse or logging collisions in the raw extract and were documented during preprocessing into `data/dataset_cleaned.csv`.

### 3.2 Data Dictionary (`data/data_dictionary.csv`)

| Column Name | Data Type | Sample Values | Nullable | Description |
|---|---|---|---|---|
| `session_id` | string (object) | `S0192`, `S0968`, `S0625` | No | Unique conversation session identifier linking multi-turn memory. |
| `turn_id` | integer (numeric) | `9`, `8`, `9` | No | Sequential 1-based turn index within a session (`1–10`). |
| `intent` | string (categorical) | `returns`, `complaint` | No | Routed NLU intent (`account`, `billing`, `complaint`, `product_info`, `returns`, `shipping`, `technical`). |
| `confidence_score` | float (numeric) | `0.813`, `0.873`, `0.679` | No | Model intent/RAG confidence (`0.601–0.998` in baseline). |
| `escalated` | integer (binary) | `0`, `0`, `0` | No | Human handoff flag (`1 = escalated`, `0 = handled by AI`). |
| `satisfaction_score` | integer (ordinal) | `4`, `4`, `4` | No | Post-turn CSAT rating on a `1–5` Likert scale. |
| `response_time_ms` | integer (numeric) | `713`, `2733`, `4998` | No | End-to-end latency in milliseconds (`200–4998` ms in baseline). |

### 3.3 Synthetic Dataset Augmentation (5,000 Rows)
Following `Dataset_Generation_Prompt.txt`, `scripts/process_and_eda.mjs` (and Python equivalent `scripts/generate_dataset.py`) generated **4,500 additional synthetic rows** across **3,000 sessions** (`S1001–S4000`) and **10 product categories** (*Smartphones & Tablets, Laptops & Workstations, Audio & Headphones, Smart Home & IoT, Wearables & Fitness, Gaming Consoles, Cloud & SaaS Subscriptions, Home Appliances, Networking & Routers, Accessories & Peripherals*), yielding:
- `data/dataset_augmented_5000.csv`: Exact 7-column schema (`5,000` rows).
- `data/dataset_rich_5000.csv`: Enriched 13-column dataset (`5,000` rows) featuring sequential timestamps (`YYYY-MM-DD HH:MM:SS`), `product_category`, `user_query`, `retrieved_context`, `llm_response`, and `is_anomaly` labeled on **173 rows (`3.46%`)** representing latency spikes (`>4,800 ms`) and confidence faults (`<0.60`).

---

## 4. Exploratory Data Analysis (EDA) & Statistical Findings

All metrics below were directly computed from the 500-row baseline dataset (`reports/eda_summary.json`).

### 4.1 Descriptive Statistics

| Metric | Mean | Std Dev | Min | Median | P75 | P95 | Max |
|---|---|---|---|---|---|---|---|
| `turn_id` | 5.466 | 2.900 | 1 | 5.5 | 8 | 10 | 10 |
| `confidence_score` | 0.794 | 0.117 | 0.601 | 0.788 | 0.894 | 0.979 | 0.998 |
| `satisfaction_score` | 3.096 | 1.415 | 1 | 3 | 4 | 5 | 5 |
| `response_time_ms` | 2,551.99 | 1,328.38 | 200 | 2,558 | 3,719.5 | 4,594.05 | 4,998 |

### 4.2 Intent-Level Breakdown

| Intent | Turns | Share (%) | Escalated | Escalation Rate (%) | Avg Confidence | Avg CSAT | Avg Latency (ms) |
|---|---|---|---|---|---|---|---|
| `billing` | 85 | 17.0% | 7 | 8.24% | 0.800 | 2.765 | 2,467.8 |
| `technical` | 80 | 16.0% | 3 | 3.75% | 0.801 | 2.975 | 2,591.5 |
| `product_info` | 73 | 14.6% | 7 | 9.59% | 0.781 | 3.137 | 2,614.6 |
| `complaint` | 71 | 14.2% | 5 | 7.04% | 0.773 | 3.296 | 2,667.6 |
| `shipping` | 65 | 13.0% | 5 | 7.69% | 0.801 | 3.031 | 2,355.5 |
| `account` | 63 | 12.6% | 3 | 4.76% | 0.824 | 3.460 | 2,356.5 |
| `returns` | 63 | 12.6% | 5 | 7.94% | 0.778 | 3.127 | 2,810.8 |

### 4.3 Key Analytical Insights & Visualizations
1. **Intent Volume vs. Escalation (`reports/figures/intent_distribution_escalation.svg`):** `billing` (`85`) and `technical` (`80`) represent a third of all traffic, while `product_info` (`9.59%`) and `billing` (`8.24%`) have the highest escalation rates—showing that missing catalog details and billing disputes drive human handoffs.
2. **CSAT Disparities (`reports/figures/satisfaction_analysis.svg`):** `billing` has the lowest CSAT (`2.765`), whereas `account` achieves the highest (`3.460`), motivating targeted RAG billing-policy grounding.
3. **Latency Distribution (`reports/figures/response_time_distribution.svg`):** Latency is broadly distributed between `200 ms` and `4,998 ms` (`P95 = 4,594.05 ms`), reinforcing the need for fast vector caching and deterministic FAQ templates for common queries.
4. **Conversation Depth vs. Escalation (`reports/figures/turn_depth_escalation.svg`):** Escalations spike at Turn 1 (`13.21%`—immediate human requests/complex issues), Turn 5 (`14.29%`), and Turn 10 (`10.87%`—unresolved deep threads), validating our multi-turn escalation rule (`turn_id >= 4` for persistent complaints).
5. **Correlation Analysis:** Linear Pearson correlations in the synthetic baseline are near zero (`confidence_vs_satisfaction = 0.033`, `confidence_vs_response_ms = -0.0615`), confirming that the raw 500-row dataset behaves largely uniformly across variables, while our augmented `5,000`-row dataset models realistic causal links between low confidence, anomalies, escalation, and CSAT.

---

## 5. System Architecture & Multi-Turn Memory Design

### 5.1 Layered Pipeline
1. **Presentation Layer:** Streamlit UI (`app/streamlit_app.py`) and interactive HTML5/CSS/JS Web App (`web_prototype/public/index.html`) featuring a live Session Memory Inspector and EDA chart gallery.
2. **API & Orchestration Layer:** FastAPI (`src/api.py`) and Node.js HTTP server (`web_prototype/server.mjs`) exposing `/health`, `/chat`, `/session/{session_id}`, `/analytics`, and `/feedback`.
3. **Conversation Memory Layer (`src/memory_store.py`):**
   - **Primary Store:** Redis (with 24-hour TTL per `chatbot:session:{session_id}`) for production low-latency access.
   - **Automatic Fallback:** SQLite (`data/memory_store.db`) or JSON store so sessions persist across server restarts without external dependencies.
   - **Memory Artifacts Maintained:**
     - *Sliding Window Buffer:* Last `10` turns (`TurnRecord`) with intent, confidence, retrieved KB IDs, and latency.
     - *Entity Extractor:* Regex & keyword extraction of `order_id` (`ORD-xxxxx`), `product_category` (mapped to the 10 categories), and `last_intent`.
     - *Rolling Summary:* Compact textual summary injected into the LLM/RAG prompt for context continuity.

---

## 6. Intent Routing, RAG Knowledge Base & Escalation Engine

### 6.1 Intent Router (`src/intent_router.py`)
Classifies incoming queries into the 7 canonical intents using weighted keyword scoring (`0.68–0.99` confidence) with **short-query memory carry-over** (if a follow-up query has `<= 6` tokens and no explicit intent keywords, it inherits `last_intent` from session memory at `0.64` confidence).

### 6.2 RAG Knowledge Base (`knowledge_base/faqs.json` & `src/rag_engine.py`)
- Contains **16 structured FAQ & policy documents** across returns, shipping, billing, account/DPDP privacy, technical troubleshooting, product specifications, escalation policy, and AI safety.
- Indexes documents into L2-normalized **TF-IDF vectors** and retrieves the `top-k = 2` documents using cosine similarity plus an intent-alignment boost (`+0.15`).
- When `OPENAI_API_KEY` is provided, `RAGEngine` calls LangChain `ChatOpenAI` (`gpt-4o-mini`) grounded strictly in the retrieved snippets and memory summary; when absent, it deterministically synthesizes grounded responses citing exact KB IDs (e.g., `KB-TEC-501`).

### 6.3 Multi-Signal Escalation Logic
A turn sets `escalated = 1` whenever any of the following triggers fire:
1. `guardrail:*` — harmful content or sensitive personal decision query detected.
2. `explicit_human_request` — customer asks for a human, agent, supervisor, or manager.
3. `low_confidence<0.65` — intent/retrieval confidence drops below threshold.
4. `multi_turn_complaint` — `intent == "complaint"` at `turn_id >= 4`.
5. `repeated_low_confidence` — two consecutive low-confidence turns within the session.

---

## 7. Ethical AI, Content Filtering & DPDP Act 2023 Compliance

In accordance with Section 8 of the Project Brief and India's DPDP Act 2023:
1. **Mandatory AI Disclosure:** On Turn 1 of every session (and on the UI banner), the chatbot states: *"I am an AI-powered customer support assistant. You can request a human support specialist at any time."*
2. **PII Redaction (`mask_pii`):** Email addresses, 13–16 digit payment card numbers, and phone numbers are masked as `[REDACTED_EMAIL]`, `[REDACTED_CARD]`, and `[REDACTED_PHONE]` prior to storage in memory logs.
3. **Harmful Content & Personal Decision Guardrail:** Prompts involving self-harm, cyberattacks/phishing, violence, medical diagnoses, legal advice, or financial investment advice are refused safely and routed for human escalation (`KB-SEC-801`).

---

## 8. Implementation, Testing & Validation Results

### 8.1 Automated Verification (`tests/prototype.test.mjs`)
All **6 automated tests** executed via `node --test tests/prototype.test.mjs` passed:
- Verified exact row counts (`500` data rows in `dataset.csv`, `5,000` data rows in `dataset_augmented_5000.csv`) and 7-column schema integrity.
- Verified PII redaction (`[REDACTED_EMAIL]`, `[REDACTED_CARD]`).
- Verified TF-IDF RAG retrieval (`KB-TEC-501` matched for Wi-Fi firmware disconnect query).
- Verified multi-turn entity memory (`ORD-99887` retained) and escalation trigger (`explicit_human_request`).
- Verified sensitive personal-decision guardrail blocking (`guardrail:sensitive_personal_decision`).
- Verified live HTTP server endpoints (`GET /health`, `GET /analytics`, `POST /chat`, `DELETE /session/:id`).

### 8.2 Python Test Suite (`tests/test_chatbot.py`)
Equivalent pytest tests (`test_ai_disclosure_and_pii_masking`, `test_multi_turn_memory_carryover`, `test_escalation_on_human_request_and_sensitive_decision`) and Python EDA scripts (`scripts/eda_analysis.py`, `notebooks/eda_analysis.ipynb`) are included in the repository for execution in Python 3.10+ environments. *(Note: On the build workstation, Node.js v24.11.0 was available and verified directly; Python runtime was not installed locally, so the Python suite is provided ready-to-run per `requirements.txt`.)*

---

## 9. Challenges, Limitations & Future Scope

- **Challenges Resolved:** Handling `13` duplicate `(session_id, turn_id)` collisions in the raw extract, synthesizing realistic 5,000-row data with sequential timestamps and `3.46%` anomalies, and ensuring seamless offline/API-free execution via deterministic RAG and SQLite fallback.
- **Limitations:** Keyword + TF-IDF intent routing handles standard phrasing well but can misclassify heavily sarcastic or multilingual queries compared to fine-tuned transformer embeddings.
- **Future Scope:** Integrate dense sentence-transformer embeddings (`BAAI/bge-small-en-v1.5`) with FAISS/Qdrant, add live agent CRM webhook handoff, and incorporate multilingual support (Hindi/English code-mixed queries).

---

## 10. Appendix

### A. 1–2 Minute Expo Demo Script
1. **0:00–0:20 (Problem & Disclosure):** Open the web dashboard (`http://127.0.0.1:8765`), point out the Ethical AI Disclosure banner and Session Memory Inspector (`S1001`).
2. **0:20–0:45 (RAG + Entity Memory):** Send *"My router ORD-48291 keeps disconnecting from Wi-Fi after firmware update"*. Highlight `intent=technical`, `KB-TEC-501` citation, and extracted entities (`order_id`, `product_category`).
3. **0:45–1:10 (Multi-Turn Follow-up & PII Guardrail):** Send a short follow-up or a message containing a test email/card to show context carryover and `[REDACTED_CARD]` DPDP protection.
4. **1:10–1:35 (Human Escalation):** Click *"Request human"* and show `escalated=1` with packaged memory summary ready for Tier-2 handoff.
5. **1:35–2:00 (EDA Analytics Tab):** Switch to the **Dataset EDA & Charts** tab to present the 500-row baseline KPIs (`7.0%` escalation rate, `3.096` CSAT, `2,552 ms` mean latency) and the 4 visualizations.

### B. AI Tool Disclosure
AI coding assistance was used to structure boilerplate FastAPI/Streamlit/Node.js scaffolding, generate the 4,500 synthetic dataset rows (`scripts/process_and_eda.mjs`), and draft documentation templates, with all dataset statistics and test outcomes verified programmatically.
