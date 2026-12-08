# ClinicalIQ

AI patient guidance assistant for Apollo Health Clinic, Bengaluru.
Built session by session during the Agentic AI Engineering course (Batch 2, October 2026)
as a Launchpad project — your own domain to apply every concept from class.

---

## Setup

**Run once before Session 1:**

```bash
# 1. Create a virtual environment
# Mac/Linux:  python3 -m venv .venv && source .venv/bin/activate
# Windows:    python -m venv .venv && .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment file and add your Groq API key
cp .env.example .env        # Mac/Linux
# copy .env.example .env    # Windows
# Edit .env and set GROQ_API_KEY

# 4. Seed the database and vector store
python data/seed.py
python data/ingest.py
```

---

## Session Folders

Sessions are released one at a time before each class. Currently released: **s01 through s12b**.

| Session | What You Build |
|---|---|
| S1 | Terminal chatbot: single-turn Groq LLM + LangGraph |
| S2 | Multi-turn memory with LangGraph checkpointer |
| S3 | Query routing: classify queries into categories |
| S4 | ChromaDB RAG: policy document retrieval + LangSmith tracing |
| S5 | SQLite tool calls: live data lookup |
| S6 | Baseline evaluation: LLM-as-judge with LangSmith Evaluate |
| S7 | MCP server: expose tools over the MCP protocol |
| S8 | MCP agent: call tools via MCP in a LangGraph while-loop |
| S9 | Compliance filter + LangSmith tracing |
| S10 | Multi-agent: Supervisor → specialist agents |
| S11 | Compliance as a standalone subgraph agent |
| S12 | Streamlit chat UI + Human-in-the-Loop (HITL) approval flow |
| S12b | Persistent cross-session memory with SqliteSaver |

Each session folder contains:
- `starter/` — your starting point with TODOs to complete
- `solution/` — reference solution (released after class)
- `tests/` — unit tests you can run to verify your work

**To run your agent after completing the TODOs:**

```bash
# Terminal agent (S1–S11):
cd s01/starter/
python -m clinicaliq.agent

# Streamlit UI (S12 onwards):
cd s12/starter/
streamlit run app.py
```

**To run the tests:**

```bash
pytest s01/tests/ -v
pytest s02/tests/ -v
# Tests use mocks — no live Groq API key required
```

---

## Reference

- PRD: `clinicaliq-prd.md`
- Glossary: `ai-glossary.md`

---

## Important

- Never commit your `.env` file — it contains your API key.
- Always run scripts from the `clinicaliq/` root directory, not from inside a session subfolder.
- Post errors in the WhatsApp group with: the error message, the script you were running, and your OS.
