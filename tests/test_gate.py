from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from compliance.gate import Call, can_contact, create_call, load_rules

IST = ZoneInfo("Asia/Kolkata")
RULES = load_rules()


def at(hh: int, mm: int = 0, day: int = 27) -> datetime:
    return datetime(2026, 11, day, hh, mm, tzinfo=IST)


def borrower(**overrides) -> dict:
    base = {
        "borrower_id": "B0001", "timezone": "Asia/Kolkata",
        "open_complaint": False, "dispute_flag": False, "do_not_contact": False, "legal_hold": False,
        "requested_callback_time": None, "contact_attempts_today": 0, "contact_attempts_7d": 0,
    }
    return {**base, **overrides}


def codes(b: dict, now: datetime) -> list[str]:
    return can_contact(b, now, RULES).reason_codes


# --- Calling window edges ---

@pytest.mark.parametrize("hh,mm,allowed", [
    (7, 59, False), (8, 0, True), (12, 0, True), (18, 59, True), (19, 0, False), (23, 30, False), (0, 0, False),
])
def test_calling_window_edges(hh, mm, allowed):
    d = can_contact(borrower(), at(hh, mm), RULES)
    assert d.allowed is allowed
    assert d.reason_codes == ([] if allowed else ["OUTSIDE_WINDOW"])


def test_window_uses_borrower_local_time():
    # 08:30 IST is 07:00 in Dubai -> outside that borrower's window.
    assert codes(borrower(timezone="Asia/Dubai"), at(8, 30)) == ["OUTSIDE_WINDOW"]
    # 20:00 IST is 18:30 in Dubai -> inside.
    assert codes(borrower(timezone="Asia/Dubai"), at(20, 0)) == []


def test_now_given_in_utc_is_converted():
    now_utc = datetime(2026, 11, 27, 4, 30, tzinfo=ZoneInfo("UTC"))  # = 10:00 IST
    assert codes(borrower(), now_utc) == []


def test_naive_now_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        can_contact(borrower(), datetime(2026, 11, 27, 10, 0), RULES)


# --- Requested callback outside the window ---

def test_requested_callback_at_21_allows_call_at_21():
    b = borrower(requested_callback_time=at(21, 0))
    assert codes(b, at(21, 0)) == []


def test_requested_callback_within_tolerance():
    b = borrower(requested_callback_time=at(21, 0))
    assert codes(b, at(21, 30)) == []           # edge of +/-30 min: allowed
    assert codes(b, at(20, 30)) == []
    assert codes(b, at(21, 31)) == ["OUTSIDE_WINDOW"]


def test_requested_callback_other_day_does_not_override():
    b = borrower(requested_callback_time=at(21, 0, day=28))
    assert codes(b, at(21, 0, day=27)) == ["OUTSIDE_WINDOW"]


def test_requested_callback_does_not_override_status_flags():
    b = borrower(requested_callback_time=at(21, 0), open_complaint=True)
    assert codes(b, at(21, 0)) == ["OPEN_COMPLAINT"]


def test_requested_callback_iso_string_and_nan_are_parsed():
    assert codes(borrower(requested_callback_time="2026-11-27T21:00:00+05:30"), at(21, 0)) == []
    assert codes(borrower(requested_callback_time=float("nan")), at(10, 0)) == []


def test_requested_callback_is_exempt_from_caps():
    b = borrower(requested_callback_time=at(15, 0), contact_attempts_today=3)
    assert codes(b, at(15, 0)) == []
    assert codes(b, at(11, 0)) == ["FREQ_CAP_DAY"]  # not the requested time -> cap applies


# --- Status flags ---

@pytest.mark.parametrize("field,code", [
    ("open_complaint", "OPEN_COMPLAINT"), ("dispute_flag", "DISPUTE"),
    ("legal_hold", "LEGAL_HOLD"), ("do_not_contact", "DO_NOT_CONTACT"),
])
def test_each_blocking_flag(field, code):
    assert codes(borrower(**{field: True}), at(10)) == [code]


# --- Frequency caps (boundaries) ---

@pytest.mark.parametrize("today,week,expected", [
    (2, 2, []), (3, 3, ["FREQ_CAP_DAY"]),
    (0, 9, []), (0, 10, ["FREQ_CAP_WEEK"]),
    (3, 10, ["FREQ_CAP_DAY", "FREQ_CAP_WEEK"]),
])
def test_frequency_caps(today, week, expected):
    assert codes(borrower(contact_attempts_today=today, contact_attempts_7d=week), at(10)) == expected


# --- Combined blocks ---

def test_combined_blocks_report_every_reason():
    b = borrower(open_complaint=True, dispute_flag=True, legal_hold=True, do_not_contact=True,
                 contact_attempts_today=5, contact_attempts_7d=12)
    d = can_contact(b, at(19, 0), RULES)
    assert not d.allowed
    assert set(d.reason_codes) == {"OPEN_COMPLAINT", "DISPUTE", "LEGAL_HOLD", "DO_NOT_CONTACT",
                                   "OUTSIDE_WINDOW", "FREQ_CAP_DAY", "FREQ_CAP_WEEK"}


# --- Rules come from config, not code ---

def test_thresholds_come_from_rules_object():
    loose = RULES.model_copy(deep=True)
    loose.frequency_caps.max_attempts_per_day = 5
    loose.calling_window.end = datetime(2000, 1, 1, 21, 0).time()
    b = borrower(contact_attempts_today=3)
    assert can_contact(b, at(20, 0), RULES).reason_codes == ["OUTSIDE_WINDOW", "FREQ_CAP_DAY"]
    assert can_contact(b, at(20, 0), loose).reason_codes == []


def test_unknown_flag_in_rules_fails_loudly():
    bad = RULES.model_copy(deep=True)
    bad.blocking_flags["no_such_field"] = "X"
    with pytest.raises(KeyError, match="no_such_field"):
        can_contact(borrower(), at(10), bad)


# --- Call recording ---

def test_create_call_is_always_recorded():
    call = create_call(borrower(), at(10), RULES, lender="Chauhan Finance")
    assert call.call_recorded is True
    assert "AI assistant" in call.disclosure_line and "recorded" in call.disclosure_line
    assert "Chauhan Finance" not in call.disclosure_line   # named only after the right party is confirmed


def test_create_call_refuses_blocked_borrower():
    with pytest.raises(PermissionError, match="OUTSIDE_WINDOW"):
        create_call(borrower(), at(7, 59), RULES, lender="Chauhan Finance")


def test_call_model_rejects_unrecorded():
    with pytest.raises(ValidationError):
        Call(borrower_id="B1", started_at=at(10), call_recorded=False, disclosure_line="x")
