# Project Synopsis — Submission Template
**HCLTech Career Shaper Programme | III Year Industry Project | 2025-26**

| Field | Details |
|---|---|
| **Project Title** | LLM-Powered Customer Support Chatbot with Memory |
| **Project No.** | 73 |
| **Domain** | LLM / Python |
| **Difficulty Level** | Advanced |
| **Duration** | 4 Weeks |
| **Format** | Individual Project |
| **Learner Name** | [FILL IN] |
| **Roll Number** | [FILL IN] |
| **College / Campus** | [FILL IN] |
| **Mentor Name** | [FILL IN] |
| **Submission Date** | [FILL IN] |

---

## 1. Problem Statement
E-commerce and SaaS customers (Who) frequently face repetitive, slow, and context-blind support interactions where chatbots forget earlier turns in a session and fail to route complex issues (What). This occurs across multi-turn digital support channels during billing disputes, returns, shipping delays, and technical troubleshooting (When/Where). Solving this is critical because uncontextualized bot replies inflate handle times, lower Customer Satisfaction (CSAT—averaging only `3.096 / 5.0` across 500 baseline turns), and miss timely human handoffs (`7.0%` baseline escalation rate) (Why). We solve this by building a context-aware, RAG-grounded support chatbot with persistent session memory, multi-signal escalation routing, and strict ethical guardrails (How).

---

## 2. Proposed Solution & Approach
We designed and implemented an end-to-end **LLM-Powered Customer Support Chatbot with Memory** combining FastAPI, Streamlit (plus an immediately runnable zero-dependency Node.js web prototype), LangChain/OpenAI integration (with a deterministic grounded RAG fallback), and Redis/SQLite persistent session memory. Each incoming message first passes through an ethical guardrail layer that enforces AI identity disclosure, filters harmful or sensitive personal-decision queries, and masks PII (emails, card numbers, phone numbers). Next, a multi-turn memory engine loads session history, extracted entities (order IDs, product categories, prior intents), and a rolling summary so follow-up questions retain full context. An intent router classifies the query across 7 support intents (`account`, `billing`, `complaint`, `product_info`, `returns`, `shipping`, `technical`), retrieves top-k grounded FAQ passages from a 16-article knowledge base via TF-IDF cosine similarity, and evaluates confidence/turn-depth rules to trigger seamless human escalation when needed.

---

## 3. System Architecture

### Data Flow Diagram (Level 0)

```mermaid
flowchart LR
    U[Customer / User] -->|Support Query & Session ID| G[Ethical Guardrails & PII Masker]
    G -->|Sanitized Query| M[Conversation Memory Store: Redis / SQLite]
    M -->|History + Entities + Summary| R[Intent Router & Escalation Engine]
    R -->|Intent Hint + Query| KB[RAG Vector Retriever: Product FAQs]
    KB -->|Top-K Grounded Context| LLM[LLM / Grounded Response Synthesizer]
    LLM -->|AI-Disclosed Reply + Escalation Flag| U
    LLM -->|Turn Telemetry| LOG[Analytics & Session Log]
```

### System Block Diagram

```mermaid
flowchart TD
    UI[Frontend UI: Streamlit / Web Prototype] --> API[Backend API: FastAPI / Node HTTP]
    API --> GD[Guardrails: AI Disclosure + Content Filter + PII Redaction]
    GD --> MEM[Memory Manager: Window Buffer + Entity Extractor + Rolling Summary]
    MEM --> NLU[Intent Router: 7 Intents + Confidence Scoring]
    NLU --> RAG[RAG Engine: TF-IDF / Vector Index over 10 Product Categories]
    RAG --> GEN[Response Generator: LangChain OpenAI or Deterministic Grounded Template]
    NLU --> ESC[Escalation Trigger: Low Confidence / Human Request / Turn Depth]
    ESC --> GEN
    GEN --> UI
```

---

## 4. Technology Stack

- **Frontend / UI:** Streamlit (`app/streamlit_app.py`) and interactive HTML5/JS Web UI (`web_prototype/public/index.html`)
- **Backend / Logic:** Python (FastAPI, Pydantic, Uvicorn) & Node.js HTTP Prototype (`web_prototype/server.mjs`)
- **Database / Memory:** Redis (primary session store) with automatic SQLite (`data/memory_store.db`) and JSON fallback
- **AI/ML Framework:** LangChain, OpenAI API (optional with offline TF-IDF cosine RAG + rule/keyword fallback), scikit-learn, pandas, numpy
- **Visualisation:** Matplotlib, Seaborn, Jupyter Notebook (`notebooks/eda_analysis.ipynb`), and automated SVG analytics (`reports/figures/*.svg`)
- **Hardware:** Standard x86_64 Windows/Linux workstation (no GPU required for TF-IDF + API inference)

---

## 5. Dataset Used

- **Dataset file name:** `data/dataset.csv` (cleaned as `data/dataset_cleaned.csv`)
- **Number of rows:** `500` rows (baseline) across `402` unique sessions; augmented to `5,000` rows (`data/dataset_augmented_5000.csv` & `data/dataset_rich_5000.csv`) across `3,000` additional sessions and `10` product categories
- **Number of columns:** `7` columns in `dataset.csv` (`13` columns in enriched `dataset_rich_5000.csv`)
- **Key columns (5+):** `session_id`, `turn_id`, `intent`, `confidence_score`, `escalated`, `satisfaction_score`, `response_time_ms`
- **Any additional data collected:** `4,500` synthetic support rows generated programmatically (`scripts/process_and_eda.mjs` & `scripts/generate_dataset.py`) with sequential timestamps (`YYYY-MM-DD HH:MM:SS`), `10` product categories, and `3.46%` (`173 / 5,000`) labeled anomalies/faults, plus `16` curated FAQ documents in `knowledge_base/faqs.json`.

---

## 6. Key Results & Metrics

- **Metric 1 — Baseline Dataset Quality & Escalation Rate:** `500 / 500` valid non-null rows (`13` duplicate `(session_id, turn_id)` pairs flagged during EDA); overall escalation rate `7.0%` (`35 / 500` turns), highest in `product_info` (`9.59%`) and `billing` (`8.24%`).
- **Metric 2 — Baseline Response Time & Confidence:** Mean latency `2,551.99 ms` (median `2,558 ms`, P95 `4,594.05 ms`); mean intent confidence `0.794` (`min 0.601`, `max 0.998`). Prototype local RAG + Memory inference executes in `< 15 ms` (excluding external LLM network latency).
- **Metric 3 — Baseline CSAT & Automated Verification:** Mean CSAT `3.096 / 5.0` (`billing` lowest at `2.765`, `account` highest at `3.460`). Automated prototype test suite (`tests/prototype.test.mjs`) passes `6 / 6` tests covering dataset schema, PII masking, RAG retrieval, multi-turn memory carryover, guardrail blocking, and HTTP endpoints.
- **Business Value Achieved:** Eliminates context loss across multi-turn conversations, grounds replies in verified policy snippets to prevent hallucinations, enforces DPDP Act 2023 PII masking, and proactively escalates frustrated or low-confidence sessions before CSAT degrades.

---

## 7. Challenges Faced & How Resolved

- **Challenge 1:** `dataset.csv` contained `13` duplicate `(session_id, turn_id)` pairs and lacked raw conversational text or product category labels for RAG testing. → **Resolution:** Built an automated data audit & cleaning pipeline (`dataset_cleaned.csv`), flagged duplicates in EDA, and constructed a 16-document FAQ knowledge base plus a 5,000-row enriched synthetic dataset (`dataset_rich_5000.csv`) with sequential timestamps and 10 product categories.
- **Challenge 2:** Ensuring the chatbot works reliably offline or without paid OpenAI/Redis credentials during evaluation and expo demos. → **Resolution:** Implemented a graceful dual-mode architecture where Redis falls back seamlessly to SQLite/JSON persistence, and OpenAI LangChain synthesis falls back to deterministic TF-IDF cosine RAG templates, alongside a zero-dependency Node.js web prototype.

---

## 8. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS. https://arxiv.org/abs/2005.11401
2. LangChain Documentation — *Conversation Memory & Retrieval Chains*. https://python.langchain.com/docs/
3. Government of India (2023). *The Digital Personal Data Protection (DPDP) Act, 2023*. Ministry of Electronics and Information Technology.
4. HCLTech Career Shaper Programme — *III Year Industry Project Guidelines (Project No. 73)*.

---

## 9. Ethical Compliance Declaration

I confirm that:
- [x] All dataset usage complies with the source licence.
- [x] No personally identifiable information (PII) is stored without consent (automatic email/card/phone redaction implemented in `src/guardrails.py` and `web_prototype/server.mjs`).
- [x] AI tools used for code/writing are disclosed in the Appendix of `docs/Project_Report.md`.
- [x] This project complies with the DPDP Act 2023 where applicable.
- [x] Chatbot explicitly discloses AI identity at session start and refuses/escalates sensitive personal decisions and harmful outputs.

Learner Signature: _________________________    Date: ________________
