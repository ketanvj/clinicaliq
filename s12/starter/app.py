"""
app.py
------
Streamlit chat UI for ClinicalIQ — Apollo Health Clinic's AI patient assistant.

Session 12: Streamlit Frontend + Human-in-the-Loop.

Architecture:
  - Streamlit chat interface wraps the S11 multi-agent graph (one small change in
    nodes.py adds the optional streaming hook — see _stream_callback below)
  - Every query passes through: Supervisor → [Doctors|Services|Escalate|Decline] → Compliance Agent
  - Human-in-the-Loop (HITL): when the Compliance Agent revises a response,
    the operator sees the revised text and must approve or discard before it
    is shown to the patient.

Run:
    streamlit run app.py   (from inside s12/starter/)
"""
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
# Token streaming — bridges llm.stream() in nodes.py to the Streamlit UI
# ---------------------------------------------------------------------------

class _StreamingState:
    """Receives tokens from nodes.py via _nodes._stream_callback and renders
    them incrementally into a Streamlit placeholder.

    HOW TO USE IN YOUR PROJECT:
      1. Add `_stream_callback = None` to your nodes.py module level.
      2. In your respond node, loop over llm.stream() and call _stream_callback(token).
      3. In app.py, set _nodes._stream_callback = _StreamingState(placeholder) before
         graph.invoke(), then set it back to None after.
    """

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
    """Return the initial state dict for graph.invoke()."""
    return {
        "customer_message":  message,
        "response":          "",
        "specialist":        "",
        "retrieved_docs":    [],
        "compliance_status": "",
    }


def get_thread_config(thread_id: str) -> dict:
    """Return the LangGraph thread config dict."""
    return {"configurable": {"thread_id": thread_id}}


def compliance_badge(status: str) -> str:
    """Return a short human-readable badge for the compliance status."""
    if status == "PASS":
        return "✅ Compliant"
    if status == "REVISED":
        return "⚠️ Revised"
    if status.startswith("FAIL"):
        return "❌ Violation"
    return ""


def needs_human_review(result: dict) -> bool:
    """Return True when the Compliance Agent revised the response."""
    return result.get("compliance_status", "") == "REVISED"


def format_route_label(result: dict) -> str:
    """Return a one-line route summary for display as a caption below each response."""
    sp    = result.get("specialist", "—")
    cs    = result.get("compliance_status", "")
    badge = compliance_badge(cs)
    label = f"Route: {sp}"
    if badge:
        label += f" | {badge}"
    return label


def is_escalated(result: dict) -> bool:
    """Return True when the query was escalated to a nurse/doctor."""
    return result.get("specialist", "") == "escalated"


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def _init_session() -> None:
    """Initialize per-browser-session state on first load."""
    if "graph" not in st.session_state:
        from langgraph.checkpoint.memory import MemorySaver
        st.session_state.graph     = build_graph(checkpointer=MemorySaver())
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages  = []
        st.session_state.routes    = []


def _sidebar() -> None:
    """Render the sidebar: branding, New Conversation, agent list, demo controls."""
    with st.sidebar:
        st.header("🏥 ClinicalIQ")
        st.caption("Apollo Health Clinic, Bengaluru")
        st.divider()

        if st.button("🔄 New Conversation", use_container_width=True):
            for key in ["graph", "thread_id", "messages", "routes", "pending_hitl"]:
                st.session_state.pop(key, None)
            st.rerun()

        if "thread_id" in st.session_state:
            st.caption(f"Session: {st.session_state.thread_id[:8]}…")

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
            help="Slow down token streaming so the cursor effect is visible. 0 = full speed.",
        )

        st.divider()
        st.subheader("Instructor tools")
        if st.button("⚠️ Force HITL Demo", use_container_width=True,
                     help="Injects a canned compliance-revised response to demonstrate the HITL approval form."):
            st.session_state.messages.append({
                "role": "user",
                "content": "What condition do I have based on my symptoms?",
            })
            st.session_state.pending_hitl = {
                "response": (
                    "For any health concerns, our clinical team is best placed to advise you. "
                    "Please book an appointment or speak with our reception team, who will connect "
                    "you with the right specialist.\n\n"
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
    """Replay all past messages from session_state into the chat UI."""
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
    """Render the HITL approval form if a compliance revision is pending.

    Returns True while the HITL form is active (blocks chat input).
    """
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
        st.session_state.messages.append({
            "role": "assistant",
            "content": SAFE_COMPLIANCE_RESPONSE,
        })
        st.session_state.routes.append(pending["route_label"])
        del st.session_state.pending_hitl
        st.rerun()

    return True


def main() -> None:
    """Main entry point — called on every Streamlit re-run."""
    st.set_page_config(
        page_title="ClinicalIQ | Apollo Health Clinic",
        page_icon="🏥",
        layout="wide",
    )
    st.title("🏥 ClinicalIQ | Apollo Health Clinic")
    st.caption("AI patient guidance assistant — Session 12: Streamlit UI + Human-in-the-Loop")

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
