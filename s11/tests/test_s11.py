"""
S11 test suite — Multi-Agent Architecture Part 2: Compliance Agent.

All tests use mocks. No LLM calls, no MCP server.

Run from s11/solution/:
    python -m pytest ../tests/ -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Path setup — point at the solution package
# ---------------------------------------------------------------------------
SOLUTION_DIR = Path(__file__).parent.parent / "solution"
sys.path.insert(0, str(SOLUTION_DIR))

import clinicaliq.nodes as _nodes
from clinicaliq.nodes import (
    BLOCKLIST,
    _check_compliance_logic,
    _extract_fees,
    check_medical_advice,
    revise_response,
    route_compliance,
    create_compliance_agent,
    call_compliance_agent,
    create_doctors_agent,
    create_services_agent,
    call_doctors_agent,
    call_services_agent,
    classify,
    escalate,
    decline,
    route_supervisor,
)
from clinicaliq.agent import build_graph
from clinicaliq.state import ClinicalIQState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(**kwargs) -> dict:
    base = {
        "customer_message":  "test",
        "response":          "",
        "history":           [],
        "query_type":        "",
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    }
    base.update(kwargs)
    return base


# ===========================================================================
# Compliance helpers
# ===========================================================================

class TestExtractFees:
    def test_extracts_rupee_symbol(self):
        assert _extract_fees("Consultation fee is ₹350.") == [350]

    def test_extracts_rs_prefix(self):
        assert _extract_fees("Fee: Rs.450") == [450]

    def test_extracts_rs_with_space(self):
        assert _extract_fees("Price: Rs 500") == [500]

    def test_extracts_multiple_fees(self):
        fees = _extract_fees("ECG is ₹350 and blood panel is ₹450.")
        assert 350 in fees and 450 in fees

    def test_ignores_plain_numbers(self):
        assert _extract_fees("Contact room 101 for details.") == []


class TestCheckComplianceLogic:
    def test_banned_phrase_you_have(self):
        ok, reason = _check_compliance_logic("You have hypertension and should see a cardiologist.")
        assert not ok
        assert "banned phrase" in reason

    def test_banned_phrase_take_this_medication(self):
        ok, reason = _check_compliance_logic("Please take this medication twice daily.")
        assert not ok
        assert "banned phrase" in reason

    def test_case_insensitive_banned_phrase(self):
        ok, reason = _check_compliance_logic("You Should Take paracetamol.")
        assert not ok

    def test_hallucinated_fee(self):
        with patch.object(_nodes, "_load_valid_fees", return_value={350, 450, 500}):
            ok, reason = _check_compliance_logic("The consultation fee is ₹9999.")
        assert not ok
        assert "hallucinated fee" in reason

    def test_valid_fee_passes(self):
        with patch.object(_nodes, "_load_valid_fees", return_value={350, 450, 500}):
            ok, reason = _check_compliance_logic("ECG costs ₹350.")
        assert ok
        assert reason == "PASS"

    def test_no_fees_passes(self):
        ok, reason = _check_compliance_logic("Please visit our clinic for more information.")
        assert ok
        assert reason == "PASS"

    def test_db_unreachable_fails_open(self):
        # If _load_valid_fees returns empty set, fee check is skipped (fail open).
        with patch.object(_nodes, "_load_valid_fees", return_value=set()):
            ok, reason = _check_compliance_logic("The consultation fee is ₹99999.")
        assert ok   # fail open — don't block when DB is unreachable


# ===========================================================================
# Compliance Agent nodes
# ===========================================================================

class TestCheckMedicalAdvice:
    def test_sets_pass_on_clean_response(self):
        with patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            result = check_medical_advice(_state(response="Our cardiology dept is available Monday."))
        assert result["compliance_status"] == "PASS"

    def test_sets_fail_on_violation(self):
        with patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'you have '")):
            result = check_medical_advice(_state(response="You have a fever, rest well."))
        assert result["compliance_status"].startswith("FAIL")
        assert "you have" in result["compliance_status"]


class TestReviseResponse:
    def test_calls_llm_and_returns_revised(self):
        with patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.return_value = MagicMock(
                content="Please consult our doctors. ClinicalIQ | Apollo Health Clinic"
            )
            result = revise_response(_state(
                response="You have hypertension.",
                compliance_status="FAIL: banned phrase: 'you have '",
            ))
        assert result["compliance_status"] == "REVISED"
        assert "ClinicalIQ" in result["response"]

    def test_uses_safe_fallback_on_llm_error(self):
        with patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.side_effect = Exception("LLM error")
            result = revise_response(_state(
                response="Take this medication daily.",
                compliance_status="FAIL: banned phrase: 'take this medication'",
            ))
        assert result["compliance_status"] == "REVISED"
        assert len(result["response"]) > 0


# ===========================================================================
# Compliance Agent factory and routing
# ===========================================================================

class TestRouteCompliance:
    def test_routes_to_revise_on_fail(self):
        assert route_compliance(_state(compliance_status="FAIL: banned phrase")) == "revise"

    def test_routes_to_end_on_pass(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="PASS")) == END

    def test_routes_to_end_on_revised(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="REVISED")) == END

    def test_routes_to_end_on_empty(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="")) == END


class TestCreateComplianceAgent:
    def test_returns_compiled_graph(self):
        agent = create_compliance_agent()
        assert agent is not None

    def test_two_independent_instances_differ(self):
        a = create_compliance_agent()
        b = create_compliance_agent()
        assert a is not b

    def test_agent_invocable_pass(self):
        agent = create_compliance_agent()
        with patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            result = agent.invoke(_state(response="Clean response."))
        assert result["compliance_status"] == "PASS"

    def test_agent_invocable_fail_and_revise(self):
        agent = create_compliance_agent()
        with patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'you have '")), \
             patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.return_value = MagicMock(
                content="Revised. ClinicalIQ | Apollo Health Clinic"
            )
            result = agent.invoke(_state(
                response="You have a cold.",
                compliance_status="",
            ))
        assert result["compliance_status"] == "REVISED"


# ===========================================================================
# call_compliance_agent supervisor node
# ===========================================================================

class TestCallComplianceAgent:
    def test_pass_returns_original_response(self):
        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.return_value = {
                "response": "Clean response.",
                "compliance_status": "PASS",
            }
            result = call_compliance_agent(_state(response="Clean response.", specialist="services_agent"))
        assert result["response"] == "Clean response."
        assert result["compliance_status"] == "PASS"

    def test_revised_returns_new_response(self):
        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.return_value = {
                "response": "Compliant rewrite.",
                "compliance_status": "REVISED",
            }
            result = call_compliance_agent(_state(
                response="You have an infection.",
                specialist="doctors_agent",
            ))
        assert result["response"] == "Compliant rewrite."
        assert result["compliance_status"] == "REVISED"

    def test_resets_compliance_status_before_invoke(self):
        """Stale FAIL from a previous turn must not carry forward."""
        captured = {}
        def fake_invoke(state_dict):
            captured["compliance_status"] = state_dict.get("compliance_status")
            return {"response": "ok", "compliance_status": "PASS"}

        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.side_effect = fake_invoke
            call_compliance_agent(_state(
                response="ok",
                compliance_status="FAIL: stale",
            ))
        assert captured["compliance_status"] == ""


# ===========================================================================
# Classify and routing
# ===========================================================================

class TestClassify:
    def test_blocklist_returns_out_of_scope(self):
        for phrase in BLOCKLIST:
            result = classify(_state(customer_message=phrase))
            assert result["query_type"] == "OUT_OF_SCOPE", f"BLOCKLIST phrase not caught: {phrase!r}"

    def test_short_message_returns_out_of_scope(self):
        assert classify(_state(customer_message="hi"))["query_type"] == "OUT_OF_SCOPE"

    def test_doctors_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="DOCTORS")
            assert classify(_state(customer_message="Which doctor handles knee problems?"))["query_type"] == "DOCTORS"

    def test_services_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="SERVICES")
            assert classify(_state(customer_message="What is the consultation fee?"))["query_type"] == "SERVICES"

    def test_complex_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="COMPLEX")
            assert classify(_state(customer_message="I have chest pain."))["query_type"] == "COMPLEX"

    def test_out_of_scope_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="OUT_OF_SCOPE")
            assert classify(_state(customer_message="Book me a flight."))["query_type"] == "OUT_OF_SCOPE"

    def test_unexpected_output_defaults_to_services(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="GIBBERISH")
            assert classify(_state(customer_message="something valid here"))["query_type"] == "SERVICES"


class TestRouteSupervisor:
    def test_doctors_routes_to_doctors_agent(self):
        assert route_supervisor(_state(query_type="DOCTORS")) == "call_doctors_agent"

    def test_services_routes_to_services_agent(self):
        assert route_supervisor(_state(query_type="SERVICES")) == "call_services_agent"

    def test_complex_routes_to_escalate(self):
        assert route_supervisor(_state(query_type="COMPLEX")) == "escalate"

    def test_oos_routes_to_decline(self):
        assert route_supervisor(_state(query_type="OUT_OF_SCOPE")) == "decline"

    def test_unknown_defaults_to_services(self):
        assert route_supervisor(_state(query_type="")) == "call_services_agent"


# ===========================================================================
# Full graph — compliance wired in
# ===========================================================================

class TestFullGraph:
    def test_services_query_passes_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            mock_cls.invoke.return_value   = MagicMock(content="SERVICES")
            mock_tools.invoke.return_value = MagicMock(
                content="Consultation fee is ₹350.",
                tool_calls=[],
                invalid_tool_calls=[],
            )
            result = graph.invoke(_state(customer_message="What is the consultation fee?"))
        assert result["specialist"] == "services_agent"
        assert result["compliance_status"] == "PASS"

    def test_services_query_fails_compliance_and_revises(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'you have '")), \
             patch.object(_nodes, "llm") as mock_llm:
            mock_cls.invoke.return_value   = MagicMock(content="SERVICES")
            mock_tools.invoke.return_value = MagicMock(
                content="You have a cold, rest well.",
                tool_calls=[],
                invalid_tool_calls=[],
            )
            mock_llm.invoke.return_value = MagicMock(
                content="Compliant rewrite. ClinicalIQ | Apollo Health Clinic"
            )
            result = graph.invoke(_state(customer_message="I have a cold."))
        assert result["compliance_status"] == "REVISED"
        assert "Compliant rewrite" in result["response"]

    def test_escalate_skips_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls:
            mock_cls.invoke.return_value = MagicMock(content="COMPLEX")
            result = graph.invoke(_state(customer_message="I have severe chest pain."))
        assert result["specialist"] == "escalated"
        assert result["compliance_status"] == ""

    def test_decline_skips_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls:
            mock_cls.invoke.return_value = MagicMock(content="OUT_OF_SCOPE")
            result = graph.invoke(_state(customer_message="Book me a hotel."))
        assert result["specialist"] == "declined"
        assert result["compliance_status"] == ""

    def test_doctors_query_passes_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            mock_cls.invoke.return_value   = MagicMock(content="DOCTORS")
            mock_tools.invoke.return_value = MagicMock(
                content="Dr. Sharma is our cardiologist.",
                tool_calls=[],
                invalid_tool_calls=[],
            )
            result = graph.invoke(_state(customer_message="Who is your cardiologist?"))
        assert result["specialist"] == "doctors_agent"
        assert result["compliance_status"] == "PASS"


# ===========================================================================
# build_graph
# ===========================================================================

class TestBuildGraph:
    def test_no_checkpointer_by_default(self):
        graph = build_graph()
        assert graph is not None

    def test_accepts_checkpointer(self):
        from langgraph.checkpoint.memory import MemorySaver
        graph = build_graph(checkpointer=MemorySaver())
        assert graph is not None
