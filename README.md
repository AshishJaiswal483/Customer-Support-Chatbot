# LLM-Powered Customer Support Chatbot with Memory (Project No. 73)

**HCLTech Career Shaper Programme — III Year Industry Project (2025–26)**  
**Domain:** LLM / Python

A context-aware customer support chatbot featuring multi-turn conversation memory (Redis + SQLite fallback), 7-class intent routing, TF-IDF / vector RAG over product FAQs across 10 product categories, confidence- and rule-based human escalation logic, ethical AI disclosure, PII redaction (DPDP Act 2023), and an interactive EDA analytics dashboard.

---

## Project Structure

```text
customer-support-chatbot-memory/
├── app/
│   └── streamlit_app.py              # Streamlit chat + memory inspector + EDA UI
├── data/
│   ├── dataset.csv                   # Original 500-row dataset from project brief
│   ├── dataset_cleaned.csv           # Cleaned & validated 500-row dataset
│   ├── dataset_augmented_5000.csv    # 5,000-row dataset (500 + 4,500 synthetic rows)
│   ├── dataset_rich_5000.csv         # 5,000-row enriched dataset (timestamps, 10 categories, anomalies, RAG text)
│   └── data_dictionary.csv           # Completed column descriptions & metadata
├── docs/
│   ├── Project_Synopsis_Submission.md # Completed HCLTech Synopsis submission template
│   └── Project_Report.md             # Comprehensive 8+ page equivalent project report + demo script
├── knowledge_base/
│   └── faqs.json                     # Product & policy FAQ knowledge base (16 curated KB articles)
├── notebooks/
│   └── eda_analysis.ipynb            # Jupyter EDA notebook with 4+ visualizations
├── reports/
│   ├── eda_summary.json              # Computed descriptive stats, intent/turn breakdowns & correlations
│   └── figures/                      # 4 generated EDA SVG visualizations
├── scripts/
│   ├── process_and_eda.mjs           # Node.js data cleaner, 5,000-row generator & SVG EDA plotter
│   ├── eda_analysis.py               # Python EDA + matplotlib/seaborn plotter
│   └── generate_dataset.py           # Python 5,000-row synthetic dataset generator
├── src/
│   ├── api.py                        # FastAPI REST backend (/chat, /session, /analytics, /feedback)
│   ├── chatbot.py                    # End-to-end chatbot orchestrator
│   ├── guardrails.py                 # AI disclosure, PII redaction, safety & personal-decision filtering
│   ├── intent_router.py              # Intent classifier + multi-trigger escalation engine
│   ├── memory_store.py               # Redis + SQLite persistent multi-turn session memory
│   └── rag_engine.py                 # TF-IDF RAG retriever + optional LangChain/OpenAI LLM synthesis
├── tests/
│   ├── prototype.test.mjs            # Node.js automated test suite (node --test)
│   └── test_chatbot.py               # Pytest unit & integration tests
├── web_prototype/
│   ├── server.mjs                    # Zero-dependency Node.js HTTP server & chatbot engine
│   └── public/index.html             # Interactive dark-mode chat UI + memory inspector + EDA charts
├── .env.example
└── requirements.txt
```

---

## Quick Start

### Option A: Zero-Dependency Live Web Prototype (Node.js v20+)

```bash
# Run automated verification tests
node --test tests/prototype.test.mjs

# Start the interactive web prototype (Chat + Memory Inspector + EDA Charts)
node web_prototype/server.mjs
```
Then open `http://127.0.0.1:8765` in your browser.

### Option B: Python Stack (FastAPI + Streamlit + LangChain)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: configure OpenAI / Redis
copy .env.example .env

# Run EDA & tests
python scripts/eda_analysis.py
pytest -v

# Start FastAPI backend
uvicorn src.api:app --reload --port 8000

# Start Streamlit UI (in another terminal)
streamlit run app/streamlit_app.py
```
