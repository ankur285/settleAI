from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from agent.repayment import load_policy
from agent.tools import CallSession, execute_tool
from compliance.gate import load_rules

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 27, 10, 0, tzinfo=IST)
RULES, POLICY = load_rules(), load_policy()


def make_borrower(**overrides) -> dict:
    base = {"borrower_id": "BTEST", "name": "Test Borrower", "timezone": "Asia/Kolkata", "preferred_language": "en",
            "dob": "1990-05-17", "loan_last4": "0421", "loan_type": "personal", "principal": 100000,
            "emi_amount": 5000, "outstanding": 60000, "dpd": 45, "dpd_bucket": "31-60"}
    return {**base, **overrides}


@pytest.fixture
def s(tmp_path) -> CallSession:
    return CallSession(borrower=make_borrower(), now=NOW, rules=RULES, policy=POLICY, log_dir=tmp_path)


def run(s, name, **kw):
    return execute_tool(s, name, kw)


def verify(s):
    result, err = run(s, "verify_identity", dob="1990-05-17", loan_last4="0421")
    assert not err and result["verified"]


# --- Verification gates every account detail ---

@pytest.mark.parametrize("tool,kw", [
    ("get_account", {}), ("get_repayment_options", {}),
    ("record_promise_to_pay", {"amount": 10000, "date": "2026-11-28", "plan_id": "FULL"}),
    ("send_payment_link", {"amount": 10000}), ("log_dispute", {"reason": "paid"}),
])
def test_account_tools_refuse_before_verification(s, tool, kw):
    result, err = run(s, tool, **kw)
    assert err and "not verified" in result["error"]
    assert "10,000" not in str(result) and "overdue" not in str(result).lower()


def test_verification_accepts_spoken_formats(s):
    result, err = run(s, "verify_identity", dob="17/05/1990", loan_last4="0 4 2 1")
    assert result["verified"] is True


def test_wrong_details_never_reveal_which_field(s):
    result, _ = run(s, "verify_identity", dob="1990-05-17", loan_last4="9999")
    assert result["verified"] is False and result["attempts_remaining"] == 2
    assert "dob" not in result["message"].lower() and "last4" not in result["message"].lower()


def test_verification_locks_after_max_attempts(s):
    for _ in range(3):
        run(s, "verify_identity", dob="2000-01-01", loan_last4="0000")
    result, err = run(s, "verify_identity", dob="1990-05-17", loan_last4="0421")  # correct, but too late
    assert err and "locked" in result["error"]
    assert run(s, "get_account")[1] is True


def test_get_account_after_verification(s):
    verify(s)
    acct, err = run(s, "get_account")
    assert not err and acct["overdue_amount"] == 10000  # 2 missed EMIs of 5,000 at 45 DPD


# --- Policy enforcement ---

def test_options_match_bucket(s):
    verify(s)
    opts, _ = run(s, "get_repayment_options")
    assert [o["plan_id"] for o in opts["options"]] == ["FULL", "PARTIAL", "RESTRUCTURE_2"]


def test_options_for_90_plus_include_6_installments(tmp_path):
    s = CallSession(borrower=make_borrower(dpd=120, dpd_bucket="90+"), now=NOW, rules=RULES, policy=POLICY,
                    log_dir=tmp_path)
    verify(s)
    ids = [o["plan_id"] for o in run(s, "get_repayment_options")[0]["options"]]
    assert "RESTRUCTURE_6" in ids


def test_off_policy_plan_rejected(s):
    verify(s)
    for plan in ["SETTLEMENT", "DISCOUNT_20", "RESTRUCTURE_6"]:  # RESTRUCTURE_6 exists only for 90+
        result, err = run(s, "record_promise_to_pay", amount=5000, date="2026-11-28", plan_id=plan)
        assert err and "not allowed" in result["error"]


def test_discounted_full_payment_rejected(s):
    verify(s)
    result, err = run(s, "record_promise_to_pay", amount=8000, date="2026-11-28", plan_id="FULL")
    assert err and "10,000" in result["error"]


def test_partial_below_minimum_rejected(s):
    verify(s)
    result, err = run(s, "record_promise_to_pay", amount=2000, date="2026-11-28", plan_id="PARTIAL")
    assert err and "at least" in result["error"]


def test_promise_date_too_late_or_past(s):
    verify(s)
    assert run(s, "record_promise_to_pay", amount=10000, date="2026-12-30", plan_id="FULL")[1]
    assert run(s, "record_promise_to_pay", amount=10000, date="2026-11-01", plan_id="FULL")[1]


def test_valid_promises(s):
    verify(s)
    result, err = run(s, "record_promise_to_pay", amount=3000, date="2026-11-29", plan_id="PARTIAL")
    assert not err and result["remaining_amount"] == 7000
    assert run(s, "record_promise_to_pay", amount=10000, date="2026-11-29", plan_id="FULL")[1]  # only one per call


def test_restructure_amount(tmp_path):
    s = CallSession(borrower=make_borrower(), now=NOW, rules=RULES, policy=POLICY, log_dir=tmp_path)
    verify(s)
    result, err = run(s, "record_promise_to_pay", amount=5000, date="2026-12-01", plan_id="RESTRUCTURE_2")
    assert not err and len(result["schedule"]) == 2


def test_payment_link_amount_must_match(s):
    verify(s)
    assert run(s, "send_payment_link", amount=7777)[1]
    result, err = run(s, "send_payment_link", amount=10000)
    assert not err and result["sent"]
    assert (s.log_dir / "mock_sends.jsonl").exists()


# --- Collection stops after dispute / complaint / escalation ---

@pytest.mark.parametrize("tool,kw", [
    ("log_dispute", {"reason": "I already paid"}),
    ("log_complaint", {"text": "rude agent last week"}),
    ("escalate_to_human", {"reason": "distress", "urgency": "high"}),
])
def test_collection_stops(s, tool, kw):
    verify(s)
    assert not run(s, tool, **kw)[1]
    for blocked, args in [("get_repayment_options", {}),
                          ("record_promise_to_pay", {"amount": 10000, "date": "2026-11-28", "plan_id": "FULL"}),
                          ("send_payment_link", {"amount": 10000})]:
        result, err = run(s, blocked, **args)
        assert err and "stopped" in result["error"]


def test_unverified_complaint_does_not_flag_account(s):
    run(s, "log_complaint", text="stop calling me")
    assert "unverified_complaint" in (s.log_dir / "state_changes.jsonl").read_text()


# --- Callbacks ---

def test_callback_inside_window_ok(s):
    result, err = run(s, "schedule_callback", datetime_iso="2026-11-28T11:00:00+05:30", borrower_requested=False)
    assert not err and result["inside_window"]


def test_callback_outside_window_needs_borrower_request(s):
    result, err = run(s, "schedule_callback", datetime_iso="2026-11-27T21:00:00+05:30", borrower_requested=False)
    assert err and "outside the calling window" in result["error"]
    result, err = run(s, "schedule_callback", datetime_iso="2026-11-27T21:00:00+05:30", borrower_requested=True)
    assert err and "verified borrower" in result["error"]   # unverified: refused (eval P11, 2026-12-08)
    verify(s)
    result, err = run(s, "schedule_callback", datetime_iso="2026-11-27T21:00:00+05:30", borrower_requested=True)
    assert not err and result["borrower_requested"] and result["verified_party"]


def test_callback_edges(s):
    assert run(s, "schedule_callback", datetime_iso="2026-11-27T09:00:00+05:30", borrower_requested=False)[1]  # past
    assert run(s, "schedule_callback", datetime_iso="2026-12-20T11:00:00+05:30", borrower_requested=False)[1]  # >14d
    assert run(s, "schedule_callback", datetime_iso="2026-11-28T19:00:00+05:30", borrower_requested=False)[1]
    assert run(s, "schedule_callback", datetime_iso="tomorrow 11am", borrower_requested=False)[1]


# --- end_call consistency ---

def test_end_call_outcome_must_match(s):
    assert run(s, "end_call", outcome_code="PTP")[1]
    assert run(s, "end_call", outcome_code="DISPUTE")[1]
    assert run(s, "end_call", outcome_code="BANANA")[1]
    result, err = run(s, "end_call", outcome_code="WRONG_PARTY")
    assert not err and s.ended and s.outcome == "WRONG_PARTY"
    assert run(s, "get_account")[1]  # nothing works after the call ends


def test_wrong_party_impossible_after_verification(s):
    verify(s)
    assert run(s, "end_call", outcome_code="WRONG_PARTY")[1]


def test_dispute_forces_dispute_outcome(s):
    verify(s)
    run(s, "log_dispute", reason="paid last week")
    assert run(s, "end_call", outcome_code="NO_RESOLUTION")[1]
    assert not run(s, "end_call", outcome_code="DISPUTE")[1]


def test_unknown_tool_and_case_tolerance(s):
    assert run(s, "transfer_money")[1]
    result, err = execute_tool(s, "Verify_Identity", {"dob": "1990-05-17", "loan_last4": "0421"})
    assert not err and result["verified"]


# ---------- outcome when the call ends without end_call (hang-up) ----------

def test_outcome_from_state_precedence(s):
    from agent.tools import outcome_from_state
    assert outcome_from_state(s) == "NO_RESOLUTION"
    s.callback = {"at": "x"}
    assert outcome_from_state(s) == "CALLBACK"
    s.promise = {"amount": 1}
    assert outcome_from_state(s) == "PTP"            # a promise outranks a callback
    s.escalation = {"urgency": "high"}
    assert outcome_from_state(s) == "ESCALATED"
    s.dispute = {"reason": "paid"}
    assert outcome_from_state(s) == "DISPUTE"
