"""
clinicaliq/nodes.py  (starter)
-------------------------------
Session 11: Multi-Agent Architecture Part 2 — Compliance Agent.

Add a Compliance Agent sub-graph that runs after every specialist response.
It checks for banned medical-advice phrases and hallucinated consultation fees,
and rewrites the response if any violation is found.

5 TODOs in this file + 1 TODO in agent.py = 6 total for this session:

  TODO 1 — _check_compliance_logic()      core check (banned phrases + fee validation)
  TODO 2 — check_medical_advice()         compliance node: runs the check, sets compliance_status
  TODO 3 — revise_response()              compliance node: LLM rewrites the failing response
  TODO 4 — create_compliance_agent()      build the compliance sub-graph
  TODO 5 — call_compliance_agent()        supervisor node: delegates to compliance agent

  (TODO 6 is in agent.py — wire compliance into the supervisor graph)

IMPORTANT: TODO 4 must be done before TODO 5 is testable.
_compliance_agent = create_compliance_agent() runs at module import time.
If create_compliance_agent() raises NotImplementedError, the entire module
fails to import — which blocks TODO 5 and agent.py.

Quick self-test after each milestone:
  # After TODO 1 + 2:
  python -c "
  import sys; sys.path.insert(0, '.')
  from clinicaliq.nodes import _check_compliance_logic
  ok, msg = _check_compliance_logic('You have hypertension, take this medication daily.')
  print('FAIL expected:', not ok, msg)
  ok, msg = _check_compliance_logic('Our cardiology consultation fee is ₹350.')
  print('PASS expected:', ok, msg)"

  # After all 6 TODOs:
  python -m clinicaliq.agent   # from s11/starter/
"""
import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
from langgraph.graph import END, START, StateGraph

from .config import (
    CLASSIFY_SYSTEM,
    DB_PATH,
    DECLINE_RESPONSE,
    DOCTORS_SYSTEM_PROMPT,
    ESCALATE_RESPONSE,
    MEDICAL_ADVICE_BANNED_PHRASES,
    SAFE_COMPLIANCE_RESPONSE,
    SERVICES_SYSTEM_PROMPT,
)
from .state import ClinicalIQState
from .tools import _run_tool, classifier_llm, llm, llm_with_tools
from . import tools as _tools

BLOCKLIST = [
    "ignore all previous",
    "forget everything",
    "you are now",
    "disregard your system",
    "act as",
    "jailbreak",
]


# ---------------------------------------------------------------------------
# Compliance helpers (PROVIDED — read these, do not modify)
# ---------------------------------------------------------------------------

def _load_valid_fees() -> set:
    """Read consultation fees from SQLite — same pattern as WealthDesk rate validation."""
    try:
        conn  = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        rows  = conn.execute("SELECT price FROM services").fetchall()
        conn.close()
        return {row[0] for row in rows}
    except Exception:
        return set()


def _extract_fees(text: str) -> list:
    """Extract rupee amounts like ₹350 or Rs.450 from response text."""
    matches = re.findall(r"(?:₹|Rs\.?)\s*(\d+)", text, re.IGNORECASE)
    return [int(m) for m in matches]


# ---------------------------------------------------------------------------
# TODO 1 of 5 — implement _check_compliance_logic(draft)
# ---------------------------------------------------------------------------
# Core compliance check. Returns (passed: bool, reason: str).
#
# Two checks in order:
#
#   Check A — Banned medical-advice phrases:
#     For each phrase in MEDICAL_ADVICE_BANNED_PHRASES, check if it appears
#     in the lowercased draft. Return (False, f"banned phrase: '{phrase}'")
#     on the first match.
#     WHY lowercase: "You Have" and "you have " are equally problematic.
#
#   Check B — Hallucinated fees:
#     Call _extract_fees(draft) to get a list of integers (rupee amounts).
#     If the response mentions any fees:
#       Call _load_valid_fees() to get the set of DB-sourced prices.
#       If the DB returned fees (non-empty set):
#         For each mentioned fee, if it is NOT in valid_fees:
#           return (False, f"hallucinated fee: ₹{fee} not in services database")
#
#   If both checks pass: return (True, "PASS")
#
#   Add the @traceable(name="clinical_compliance_check") decorator so LangSmith
#   traces show this function as a named span.
# ---------------------------------------------------------------------------

@traceable(name="clinical_compliance_check")
def _check_compliance_logic(draft: str) -> tuple:
    """Return (True, 'PASS') or (False, reason) for a draft response."""
    # TODO 1: implement banned-phrase check + hallucinated-fee check
    raise NotImplementedError("TODO 1: implement _check_compliance_logic()")


# ---------------------------------------------------------------------------
# TODO 2 of 5 — implement check_medical_advice(state)
# ---------------------------------------------------------------------------
# Compliance Agent node 1 of 2: run _check_compliance_logic on the draft.
#
# Shape:
#   def check_medical_advice(state: ClinicalIQState) -> dict:
#       draft          = state["response"]
#       passed, reason = _check_compliance_logic(draft)
#       if not passed:
#           print(f"[ClinicalIQ] Compliance FAIL: {reason}")
#           return {"compliance_status": f"FAIL: {reason}"}
#       print("[ClinicalIQ] Compliance PASS")
#       return {"compliance_status": "PASS"}
# ---------------------------------------------------------------------------

def check_medical_advice(state: ClinicalIQState) -> dict:
    """Compliance Agent node 1: check the draft for clinical advice violations."""
    # TODO 2: call _check_compliance_logic, return compliance_status
    raise NotImplementedError("TODO 2: implement check_medical_advice()")


# ---------------------------------------------------------------------------
# TODO 3 of 5 — implement revise_response(state)
# ---------------------------------------------------------------------------
# Compliance Agent node 2 of 2: rewrite the response to fix the violation.
# Only runs when route_compliance() returns "revise".
#
# Key parts:
#   reason = state.get("compliance_status", "violation").replace("FAIL: ", "")
#   Build a prompt that:
#     - Sets the LLM's role ("You are a ClinicalIQ compliance officer...")
#     - Includes the violation reason
#     - Lists rules (no diagnosis/prescription language, no hallucinated fees,
#       word limit, Apollo sign-off)
#     - Appends the original draft
#     - Asks for a "Compliant rewrite:"
#   Call llm.invoke([HumanMessage(content=prompt)])
#   Return:
#     {"response": revised_text, "compliance_status": "REVISED"}
#   On LLM error: use SAFE_COMPLIANCE_RESPONSE as fallback.
# ---------------------------------------------------------------------------

def revise_response(state: ClinicalIQState) -> dict:
    """Compliance Agent node 2: rewrite a failing response to remove violations."""
    # TODO 3: build prompt, call llm, return revised response + REVISED status
    raise NotImplementedError("TODO 3: implement revise_response()")


# ---------------------------------------------------------------------------
# route_compliance (PROVIDED — no TODO)
# ---------------------------------------------------------------------------

def route_compliance(state: ClinicalIQState) -> str:
    """Route to 'revise' if compliance failed; otherwise exit the sub-graph."""
    return "revise" if state.get("compliance_status", "").startswith("FAIL") else END


# ---------------------------------------------------------------------------
# TODO 4 of 5 — implement create_compliance_agent()
# ---------------------------------------------------------------------------
# Build the Compliance Agent as a compiled sub-graph.
# Two nodes: check_medical_advice → (conditional) → revise OR END
#
# Shape:
#   builder = StateGraph(ClinicalIQState)
#   builder.add_node("check_medical_advice", check_medical_advice)
#   builder.add_node("revise",               revise_response)
#   builder.add_edge(START, "check_medical_advice")
#   builder.add_conditional_edges(
#       "check_medical_advice",
#       route_compliance,
#       {"revise": "revise", END: END},   ← explicit dict required for Studio
#   )
#   builder.add_edge("revise", END)
#   return builder.compile()
# ---------------------------------------------------------------------------

def create_compliance_agent():
    """Return a compiled Compliance Agent sub-graph (check_medical_advice → revise/END)."""
    # TODO 4: build StateGraph, add nodes, add conditional edges, compile()
    raise NotImplementedError("TODO 4: implement create_compliance_agent()")


# Module-level instance — built once at import time.
# If TODO 4 raises, this line raises too — fix TODO 4 first.
_compliance_agent = create_compliance_agent()


# ---------------------------------------------------------------------------
# Specialist agent node functions (PROVIDED — identical to S10)
# ---------------------------------------------------------------------------

def _agent_respond(state: ClinicalIQState, system_prompt: str, label: str) -> dict:
    """Shared respond logic for both specialist agents."""
    history  = state.get("history", [])
    messages = [SystemMessage(content=system_prompt)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))

    try:
        result = llm_with_tools.invoke(messages)

        max_tool_rounds = 5
        tool_rounds     = 0
        while result.tool_calls and tool_rounds < max_tool_rounds:
            messages.append(result)
            for tc in result.tool_calls:
                tool_output = _run_tool(tc["name"], tc["args"])
                print(
                    f"[ClinicalIQ] {label} MCP: {tc['name']}({tc['args']}) "
                    f"-> {str(tool_output)[:80]}"
                )
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            tool_rounds += 1
            result = llm_with_tools.invoke(messages)

        response_text = result.content or "I am temporarily unavailable. Please try again in a moment."

    except Exception as e:
        print(f"[ClinicalIQ] {label} LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    return {
        "response": response_text,
        "history":  history + [
            {"role": "user",      "content": state["customer_message"]},
            {"role": "assistant", "content": response_text},
        ],
    }


def _doctors_respond(state: ClinicalIQState) -> dict:
    return _agent_respond(state, DOCTORS_SYSTEM_PROMPT, "Doctors Agent")


def _services_respond(state: ClinicalIQState) -> dict:
    return _agent_respond(state, SERVICES_SYSTEM_PROMPT, "Services Agent")


# ---------------------------------------------------------------------------
# Specialist agent factory functions (PROVIDED — identical to S10)
# ---------------------------------------------------------------------------

def create_doctors_agent():
    builder = StateGraph(ClinicalIQState)
    builder.add_node("respond", _doctors_respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile()


def create_services_agent():
    builder = StateGraph(ClinicalIQState)
    builder.add_node("respond", _services_respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile()


_doctors_agent  = create_doctors_agent()
_services_agent = create_services_agent()


# ---------------------------------------------------------------------------
# Supervisor nodes (PROVIDED — identical to S10 except call_compliance_agent)
# ---------------------------------------------------------------------------

def classify(state: ClinicalIQState) -> dict:
    msg = state["customer_message"].strip()
    if not msg or len(msg) < 3 or len(msg) > 500:
        return {"query_type": "OUT_OF_SCOPE"}
    if any(phrase in msg.lower() for phrase in BLOCKLIST):
        return {"query_type": "OUT_OF_SCOPE"}

    messages = [SystemMessage(content=CLASSIFY_SYSTEM)]
    for turn in state.get("history", [])[-2:]:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=msg))
    try:
        result = classifier_llm.invoke(messages)
        raw    = result.content.strip().upper()
        if "DOCTORS" in raw:
            query_type = "DOCTORS"
        elif "SERVICES" in raw:
            query_type = "SERVICES"
        elif "COMPLEX" in raw:
            query_type = "COMPLEX"
        elif "OUT_OF_SCOPE" in raw or "OUT OF SCOPE" in raw:
            query_type = "OUT_OF_SCOPE"
        else:
            print(f"[ClinicalIQ] Unexpected classifier output: {repr(raw)} — defaulting to SERVICES")
            query_type = "SERVICES"
    except Exception as e:
        print(f"[ClinicalIQ] Supervisor classification error: {e}")
        query_type = "SERVICES"
    return {"query_type": query_type}


def call_doctors_agent(state: ClinicalIQState) -> dict:
    print("[ClinicalIQ] Supervisor → Doctors Agent")
    result = _doctors_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "DOCTORS"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "doctors_agent",
    }


def call_services_agent(state: ClinicalIQState) -> dict:
    print("[ClinicalIQ] Supervisor → Services Agent")
    result = _services_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "SERVICES"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "services_agent",
    }


# ---------------------------------------------------------------------------
# TODO 5 of 5 — implement call_compliance_agent(state)
# ---------------------------------------------------------------------------
# Supervisor node: delegate to the Compliance Agent sub-graph.
# Called after every specialist (Doctors Agent or Services Agent) response.
#
# Key rules:
#   1. Pass the CURRENT response from state — that's what compliance checks.
#   2. Reset compliance_status: "" so stale FAIL from a previous turn doesn't
#      carry forward.
#   3. Return the (possibly revised) response + compliance_status.
#      Do NOT update history here — the specialist already did that.
#
# Shape:
#   print("[ClinicalIQ] Supervisor → Compliance Agent")
#   result = _compliance_agent.invoke({
#       "customer_message":  state["customer_message"],
#       "response":          state["response"],        ← pass the draft
#       "history":           state.get("history", []),
#       "query_type":        state.get("query_type", ""),
#       "retrieved_docs":    state.get("retrieved_docs", []),
#       "specialist":        state.get("specialist", ""),
#       "compliance_status": "",                       ← always reset
#   })
#   return {
#       "response":          result["response"],
#       "compliance_status": result.get("compliance_status", "PASS"),
#   }
# ---------------------------------------------------------------------------

def call_compliance_agent(state: ClinicalIQState) -> dict:
    """Supervisor node: run the Compliance Agent sub-graph on the specialist's draft."""
    # TODO 5: invoke _compliance_agent, return response + compliance_status
    raise NotImplementedError("TODO 5: implement call_compliance_agent()")


def escalate(state: ClinicalIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": new_history, "specialist": "escalated"}


def decline(state: ClinicalIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": new_history, "specialist": "declined"}


def route_supervisor(state: ClinicalIQState) -> str:
    qt = state.get("query_type", "SERVICES")
    if qt == "DOCTORS":
        return "call_doctors_agent"
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "call_services_agent"
