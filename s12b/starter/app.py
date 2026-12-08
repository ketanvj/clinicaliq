"""
app.py
------
Streamlit chat UI for ClinicalIQ — Apollo Health Clinic's AI patient assistant.

Session 12b: Persistent Conversation Memory — SqliteSaver.

What changed from S12:
  - _init_session() uses SqliteSaver instead of MemorySaver. (TODO 1)
    Graph state now survives a server restart.
  - Sidebar shows recent conversations as clickable links. (provided)
  - _load_checkpoint_to_ui() restores the last checkpoint turn into the chat UI
    when resuming, so the conversation doesn't look blank. (provided)

Run:
    streamlit run app.py   (from inside s12b/starter/)
"""
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as _components
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

from clinicaliq.agent import build_graph                      # noqa: E402
from clinicaliq.config import SAFE_COMPLIANCE_RESPONSE        # noqa: E402
import clinicaliq.nodes as _nodes                             # noqa: E402


# ---------------------------------------------------------------------------
# Token streaming (unchanged from S12)
# ---------------------------------------------------------------------------

class _StreamingState:
    def __init__(self, placeholder, token_delay: float = 0.0) -> None:
        self._placeholder = placeholder
        self._text = ""
        self._delay = token_delay

    def __call__(self, token: str) -> None:
        self._text += token
        self._placeholder.markdown(self._text + "▌")
        if self._delay > 0:
            time.sleep(self._delay)

    @property
    def text(self) -> str:
        return self._text


# ---------------------------------------------------------------------------
# Helper functions (pure, testable — no Streamlit calls)
# ---------------------------------------------------------------------------

def build_input_state(message: str) -> dict:
    return {
        "customer_message":  message,
        "response":          "",
        "specialist":        "",
        "retrieved_docs":    [],
        "compliance_status": "",
    }


def get_thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def compliance_badge(status: str) -> str:
    if status == "PASS":
        return "✅ Compliant"
    if status == "REVISED":
        return "⚠️ Revised"
    if status.startswith("FAIL"):
        return "❌ Violation"
    return ""


def needs_human_review(result: dict) -> bool:
    return result.get("compliance_status", "") == "REVISED"


def format_route_label(result: dict) -> str:
    sp    = result.get("specialist", "—")
    cs    = result.get("compliance_status", "")
    badge = compliance_badge(cs)
    label = f"Route: {sp}"
    if badge:
        label += f" | {badge}"
    return label


def is_escalated(result: dict) -> bool:
    return result.get("specialist", "") == "escalated"


# ---------------------------------------------------------------------------
# S12b: Checkpoint helpers (PROVIDED — do not modify)
# ---------------------------------------------------------------------------

def _get_recent_conversations(conn, graph, current_thread_id: str) -> list[dict]:
    if conn is None or graph is None:
        return []
    try:
        cursor = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 20"
        )
        candidates = [row[0] for row in cursor.fetchall() if row[0] != current_thread_id]
        conversations = []
        for tid in candidates:
            if len(conversations) >= 5:
                break
            state = graph.get_state({"configurable": {"thread_id": tid}})
            if state and state.values:
                msg = state.values.get("customer_message", "")
                if msg:
                    label = (msg[:50] + "…") if len(msg) > 50 else msg
                    conversations.append({"id": tid, "label": label})
        return conversations
    except Exception:
        return []


def _load_checkpoint_to_ui(graph, thread_id: str) -> None:
    try:
        config  = get_thread_config(thread_id)
        state   = graph.get_state(config)
        if not (state and state.values):
            return
        history = state.values.get("history", [])
        sp      = state.values.get("specialist", "")

        if not history:
            msg  = state.values.get("customer_message", "")
            resp = state.values.get("response", "")
            if msg and resp:
                history = [
                    {"role": "user",      "content": msg},
                    {"role": "assistant", "content": resp},
                ]

        if history:
            st.session_state.messages = [
                {"role": t["role"], "content": t["content"]} for t in history
            ]
            assistant_count = sum(1 for t in history if t["role"] == "assistant")
            routes = ["Route: —"] * (assistant_count - 1)
            if assistant_count:
                routes.append(f"Route: {sp}" if sp else "Route: —")
            st.session_state.routes = routes
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def _init_session() -> None:
    """Initialize per-browser-session state on first load.

    TODO 1: Replace MemorySaver with SqliteSaver for persistent memory.

    Current code (S12 — in-memory only):
        from langgraph.checkpoint.memory import MemorySaver
        st.session_state.graph = build_graph(checkpointer=MemorySaver())

    Replace with (S12b — persists to disk):
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver
        from clinicaliq.config import CHECKPOINT_DB
        conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
        st.session_state.conn  = conn
        st.session_state.graph = build_graph(checkpointer=SqliteSaver(conn))

    WHY: MemorySaver is in-process RAM — lost on server restart. SqliteSaver
    writes each checkpoint to a .db file, so conversations survive restarts.
    """
    if "graph" not in st.session_state:
        from langgraph.checkpoint.memory import MemorySaver
        st.session_state.graph = build_graph(checkpointer=MemorySaver())  # TODO 1: replace with SqliteSaver

        qp_id     = st.query_params.get("thread_id", "").strip()
        resume_id = st.session_state.pop("_resume_thread_id", None)
        env_id    = os.getenv("DEMO_THREAD_ID", "").strip()
        thread_id = qp_id or resume_id or env_id or str(uuid4())

        st.session_state.thread_id = thread_id
        st.session_state.messages  = []
        st.session_state.routes    = []

        if qp_id or resume_id or env_id:
            _load_checkpoint_to_ui(st.session_state.graph, thread_id)


def _sidebar() -> None:
    with st.sidebar:
        st.header("🏥 ClinicalIQ")
        st.caption("Apollo Health Clinic, Bengaluru")
        st.divider()

        if st.button("🔄 New Conversation", use_container_width=True):
            for key in ["graph", "thread_id", "messages", "routes", "pending_hitl"]:
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()

        st.subheader("💾 Recent conversations")
        convs = _get_recent_conversations(
            st.session_state.get("conn"),
            st.session_state.get("graph"),
            st.session_state.get("thread_id", ""),
        )
        if convs:
            links_html = "".join(
                f'<div style="margin:4px 0">'
                f'<a href="?thread_id={conv["id"]}" target="_self" '
                f'style="font-size:0.85rem;color:#1f77b4;text-decoration:none;'
                f'white-space:nowrap;overflow:hidden;display:block;text-overflow:ellipsis;" '
                f'title="{conv["label"]}">'
                f'🗨 {conv["label"]}</a></div>'
                for conv in convs
            )
            st.markdown(links_html, unsafe_allow_html=True)
        else:
            st.caption("No previous conversations yet.")

        st.divider()
        st.subheader("Agents")
        st.markdown(
            "- **Supervisor** — classifies query\n"
            "- **Doctors Agent** — finds right specialist\n"
            "- **Services Agent** — fees, booking, prep\n"
            "- **Compliance Agent** — medical ethics check\n"
            "- **Human-in-the-Loop** — reviews revisions"
        )

        st.divider()
        st.subheader("Demo settings")
        st.session_state["token_delay"] = st.slider(
            "Token delay (ms)",
            min_value=0, max_value=100, value=st.session_state.get("token_delay", 0),
            step=5,
        )

        st.divider()
        st.subheader("Instructor tools")
        if st.button("⚠️ Force HITL Demo", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "What condition do I have based on my symptoms?",
            })
            st.session_state.pending_hitl = {
                "response": (
                    "For any health concerns, our clinical team is best placed to advise you. "
                    "Please book an appointment or speak with our reception team.\n\n"
                    "ClinicalIQ | Apollo Health Clinic"
                ),
                "route_label": "Route: services_agent | ⚠️ Revised",
            }
            st.rerun()


def _scroll_to_bottom() -> None:
    _components.html(
        """<script>
            window.parent.document
                .querySelector('[data-testid="stMain"]')
                .scrollTo(0, 999999);
        </script>""",
        height=0,
        scrolling=False,
    )


def _render_history() -> None:
    messages = st.session_state.get("messages", [])
    routes   = st.session_state.get("routes",   [])
    assistant_idx = 0
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if assistant_idx < len(routes):
                st.caption(routes[assistant_idx])
            assistant_idx += 1
    if messages:
        _scroll_to_bottom()


def _handle_hitl() -> bool:
    if "pending_hitl" not in st.session_state:
        return False

    pending = st.session_state.pending_hitl
    st.warning(
        "⚠️ **Compliance Review Required** — The Compliance Agent revised this response. "
        "Please review and approve before sending to the patient."
    )

    with st.form("hitl_approval"):
        edited = st.text_area(
            "Review and edit the response if needed:",
            value=pending["response"],
            height=220,
        )
        col1, col2 = st.columns(2)
        approved  = col1.form_submit_button("✅ Approve & Send", use_container_width=True)
        discarded = col2.form_submit_button("❌ Discard",         use_container_width=True)

    if approved:
        st.session_state.messages.append({"role": "assistant", "content": edited})
        st.session_state.routes.append(pending["route_label"])
        del st.session_state.pending_hitl
        st.rerun()
    elif discarded:
        st.session_state.messages.append({"role": "assistant", "content": SAFE_COMPLIANCE_RESPONSE})
        st.session_state.routes.append(pending["route_label"])
        del st.session_state.pending_hitl
        st.rerun()

    return True


def main() -> None:
    st.set_page_config(
        page_title="ClinicalIQ | Apollo Health Clinic",
        page_icon="🏥",
        layout="wide",
    )
    st.title("🏥 ClinicalIQ | Apollo Health Clinic")
    st.caption("AI patient guidance assistant — Session 12b: Persistent Conversation Memory")

    _init_session()
    _sidebar()
    _render_history()

    hitl_active = _handle_hitl()

    if not hitl_active:
        prompt = st.chat_input("How can we help you today?")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                placeholder = st.empty()

            delay_ms = st.session_state.get("token_delay", 0)
            streamer = _StreamingState(placeholder, token_delay=delay_ms / 1000)
            _nodes._stream_callback = streamer
            try:
                result = st.session_state.graph.invoke(
                    build_input_state(prompt),
                    config=get_thread_config(st.session_state.thread_id),
                )
            finally:
                _nodes._stream_callback = None

            route_label = format_route_label(result)

            if needs_human_review(result):
                placeholder.empty()
                st.session_state.pending_hitl = {
                    "response":    result["response"],
                    "route_label": route_label,
                }
                st.rerun()
            else:
                if is_escalated(result):
                    placeholder.warning(result["response"])
                else:
                    placeholder.markdown(result["response"])
                st.caption(route_label)
                st.session_state.messages.append({"role": "assistant", "content": result["response"]})
                st.session_state.routes.append(route_label)


if __name__ == "__main__":
    main()
