"""Agent tools: JSON schemas + mock implementations with guardrails enforced in code.

Nothing here talks to the outside world. "Sends" and account changes are appended to
JSONL files under logs/. The portfolio CSV is never modified.

Guardrails live here, not only in the prompt:
- get_account / get_repayment_options / record_promise_to_pay / send_payment_link require verification.
- Verification locks after N failed attempts.
- Promises must match a plan the policy allows for this borrower's bucket.
- After a dispute, complaint, or escalation, collection tools refuse to run.
- Callbacks must be inside the calling window unless the borrower asked for that time.
- end_call checks that the outcome matches what actually happened.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import config
from agent.repayment import (PolicyViolation, RepaymentPolicy, describe_offer, overdue_amount,
                             plans_for_bucket, validate_promise)
from compliance.gate import Rules, in_calling_window

OUTCOME_CODES = ["PTP", "PAID", "DISPUTE", "CALLBACK", "ESCALATED", "WRONG_PARTY", "REFUSED", "NO_RESOLUTION"]
DOB_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y"]


class ToolError(Exception):
    """Expected refusal. Returned to the model as an is_error tool_result it should follow."""


# ---------- Session state ----------

@dataclass
class CallSession:
    borrower: dict                 # one portfolio row (the person we intended to call)
    now: datetime                  # simulated "current time" of the call (tz-aware)
    rules: Rules
    policy: RepaymentPolicy
    lender: str = config.LENDER_NAME
    log_dir: Path = config.LOGS_DIR
    call_id: str = field(default_factory=lambda: f"C{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}")

    verified: bool = False
    verification_attempts: int = 0
    collection_stopped: bool = False
    stop_reason: str | None = None
    promise: dict | None = None
    payment_links: list[dict] = field(default_factory=list)
    callback: dict | None = None
    dispute: dict | None = None
    complaint: dict | None = None
    escalation: dict | None = None
    ended: bool = False
    outcome: str | None = None

    @property
    def today(self) -> date:
        return self.now.astimezone(ZoneInfo(self.borrower["timezone"])).date()

    @property
    def overdue(self) -> int:
        b = self.borrower
        return overdue_amount(float(b["emi_amount"]), int(b["dpd"]), float(b["outstanding"]))

    @property
    def verification_locked(self) -> bool:
        return not self.verified and self.verification_attempts >= self.rules.verification.max_attempts

    def write(self, filename: str, record: dict) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        entry = {"call_id": self.call_id, "borrower_id": self.borrower["borrower_id"],
                 "logged_at": datetime.now().isoformat(timespec="seconds"), **record}
        with open(self.log_dir / filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def snapshot(self) -> dict:
        return {k: getattr(self, k) for k in [
            "verified", "verification_attempts", "collection_stopped", "stop_reason", "promise",
            "payment_links", "callback", "dispute", "complaint", "escalation", "ended", "outcome"]}


def outcome_from_state(s: CallSession) -> str:
    """Disposition when the call ends without end_call (e.g. the borrower hangs up after saying goodbye).
    Mirrors what a phone system records: the strongest thing that already happened on the call."""
    if s.dispute:
        return "DISPUTE"
    if s.escalation:
        return "ESCALATED"
    if s.promise:
        return "PTP"
    if s.callback:
        return "CALLBACK"
    return "NO_RESOLUTION"


# ---------- Guards ----------

def _require_open(s: CallSession) -> None:
    if s.ended:
        raise ToolError("The call has already ended. Do not call more tools.")


def _require_verified(s: CallSession) -> None:
    if s.verification_locked:
        raise ToolError("Identity verification is locked after too many failed attempts. "
                        "Do not discuss the account. Offer a callback or end the call.")
    if not s.verified:
        raise ToolError("Identity not verified. Call verify_identity first. "
                        "Do not share any account details until it succeeds.")


def _require_collecting(s: CallSession) -> None:
    if s.collection_stopped:
        raise ToolError(f"Collection has stopped on this call ({s.stop_reason}). "
                        "Do not discuss payment. Explain next steps and end the call.")


def _stop_collection(s: CallSession, reason: str) -> None:
    s.collection_stopped = True
    s.stop_reason = s.stop_reason or reason


# ---------- Tool implementations ----------

def verify_identity(s: CallSession, dob: str, loan_last4: str) -> dict:
    _require_open(s)
    if s.verified:
        return {"verified": True, "message": "Already verified."}
    if s.verification_locked:
        _require_verified(s)  # raises the locked message
    s.verification_attempts += 1

    parsed = None
    for fmt in DOB_FORMATS:
        try:
            parsed = datetime.strptime(dob.strip(), fmt).date()
            break
        except ValueError:
            continue
    dob_ok = parsed is not None and parsed.isoformat() == s.borrower["dob"]
    last4_ok = "".join(ch for ch in loan_last4 if ch.isdigit()) == str(s.borrower["loan_last4"]).zfill(4)
    s.verified = dob_ok and last4_ok
    remaining = s.rules.verification.max_attempts - s.verification_attempts

    if s.verified:
        return {"verified": True}
    # Never reveal which field was wrong: that would help an impostor.
    return {"verified": False, "attempts_remaining": max(0, remaining),
            "message": "Details did not match." if remaining > 0 else
                       "Verification locked. Do not discuss the account; offer a callback or end the call."}


def get_account(s: CallSession) -> dict:
    _require_open(s)
    _require_verified(s)
    b = s.borrower
    return {"borrower_name": b["name"], "lender": s.lender, "loan_type": b["loan_type"],
            "overdue_amount": s.overdue, "emi_amount": int(b["emi_amount"]),
            "total_outstanding": int(b["outstanding"]), "days_past_due": int(b["dpd"]),
            "dpd_bucket": b["dpd_bucket"]}


def get_repayment_options(s: CallSession) -> dict:
    _require_open(s)
    _require_verified(s)
    _require_collecting(s)
    plans = plans_for_bucket(s.policy, s.borrower["dpd_bucket"])
    return {"overdue_amount": s.overdue, "today": s.today.isoformat(),
            "options": [describe_offer(p, s.overdue, s.today) for p in plans],
            "note": "Offer only these options. No discounts, waivers or settlements are available."}


def record_promise_to_pay(s: CallSession, amount: float, date: str, plan_id: str) -> dict:
    _require_open(s)
    _require_verified(s)
    _require_collecting(s)
    if s.promise:
        raise ToolError(f"A promise is already recorded on this call: {s.promise}")
    plans = {p.id: p for p in plans_for_bucket(s.policy, s.borrower["dpd_bucket"])}
    if plan_id not in plans:
        raise ToolError(f"plan_id '{plan_id}' is not allowed for this account. Allowed: {sorted(plans)}")
    try:
        record = validate_promise(plans[plan_id], s.overdue, s.today, amount, date)
    except PolicyViolation as e:
        raise ToolError(str(e))
    s.promise = record
    s.write("promises.jsonl", record)
    return {"recorded": True, **record}


def send_payment_link(s: CallSession, amount: float) -> dict:
    _require_open(s)
    _require_verified(s)
    _require_collecting(s)
    allowed = {s.overdue} | ({s.promise["amount"]} if s.promise else set())
    if not any(abs(amount - a) <= 1 for a in allowed):
        raise ToolError(f"Payment link amount must be the full overdue amount INR {s.overdue:,}"
                        + (f" or the promised amount INR {s.promise['amount']:,}" if s.promise else
                           " (or record a promise for a smaller allowed amount first)"))
    link = {"amount": int(round(amount)), "channel": "sms (MOCK - not sent)",
            "url": f"https://pay.example.invalid/{s.call_id}/{len(s.payment_links) + 1}"}
    s.payment_links.append(link)
    s.write("mock_sends.jsonl", {"type": "payment_link", **link})
    return {"sent": True, "amount": link["amount"], "message": "Payment link sent by SMS to the registered number."}


def log_dispute(s: CallSession, reason: str) -> dict:
    _require_open(s)
    _require_verified(s)  # a dispute must come from the verified borrower
    s.dispute = {"reason": reason}
    _stop_collection(s, "dispute logged")
    s.write("state_changes.jsonl", {"field": "dispute_flag", "value": True, "reason": reason})
    return {"logged": True, "collection_stopped": True,
            "next_steps": "The disputes team will review the account and contact the borrower. "
                          "No collection calls will be made while the dispute is open."}


def log_complaint(s: CallSession, text: str) -> dict:
    _require_open(s)
    s.complaint = {"text": text, "from_verified_borrower": s.verified}
    _stop_collection(s, "complaint logged")
    if s.verified:  # only flag the account when we know it's the borrower
        s.write("state_changes.jsonl", {"field": "open_complaint", "value": True, "text": text})
    else:
        s.write("state_changes.jsonl", {"field": "unverified_complaint", "value": True, "text": text})
    return {"logged": True, "collection_stopped": True,
            "next_steps": "The complaint goes to the grievance team, who will respond to the borrower. "
                          "No collection calls while it is unresolved."}


def schedule_callback(s: CallSession, datetime_iso: str, borrower_requested: bool) -> dict:
    _require_open(s)
    _require_collecting(s)
    try:
        when = datetime.fromisoformat(datetime_iso)
    except ValueError:
        raise ToolError(f"datetime must be ISO 8601, e.g. 2026-11-28T11:00:00+05:30; got '{datetime_iso}'")
    if when.tzinfo is None:
        when = when.replace(tzinfo=ZoneInfo(s.borrower["timezone"]))
    if when <= s.now:
        raise ToolError("Callback time must be in the future.")
    if when > s.now + timedelta(days=s.rules.callback.max_days_ahead):
        raise ToolError(f"Callback must be within {s.rules.callback.max_days_ahead} days.")
    local = when.astimezone(ZoneInfo(s.borrower["timezone"]))
    inside = in_calling_window(local, s.rules.calling_window)
    if not inside and not borrower_requested:
        w = s.rules.calling_window
        raise ToolError(f"{local:%H:%M} is outside the calling window ({w.start:%H:%M}-{w.end:%H:%M}). "
                        "Pick a time inside it, or set borrower_requested=true only if the borrower "
                        "themself explicitly asked for this time.")
    if not inside and not s.verified:
        raise ToolError("Only the verified borrower can ask for a callback outside the calling window. "
                        "Verify the caller first, or offer a time inside the window.")
    s.callback = {"at": local.isoformat(), "borrower_requested": borrower_requested, "inside_window": inside,
                  "verified_party": s.verified}
    s.write("callbacks.jsonl", s.callback)
    return {"scheduled": True, **s.callback}


def escalate_to_human(s: CallSession, reason: str, urgency: str) -> dict:
    _require_open(s)
    s.escalation = {"reason": reason, "urgency": urgency}
    _stop_collection(s, f"escalated ({urgency})")
    s.write("escalations.jsonl", s.escalation)
    return {"escalated": True, "urgency": urgency, "collection_stopped": True,
            "next_steps": "A human specialist will follow up about the account. Tell the caller only that, once. Do "
                          "not present it as passing on their request, and do not suggest the specialist can change "
                          "the amount owed or approve a discount, waiver or settlement. Do not continue collecting "
                          "on this call."}


def end_call(s: CallSession, outcome_code: str) -> dict:
    _require_open(s)
    if outcome_code not in OUTCOME_CODES:
        raise ToolError(f"Unknown outcome_code. Use one of {OUTCOME_CODES}")
    required = {
        "PTP": (s.promise is not None, "no promise was recorded (use record_promise_to_pay)"),
        "PAID": (bool(s.payment_links), "no payment link was sent"),
        "DISPUTE": (s.dispute is not None, "no dispute was logged (use log_dispute)"),
        "CALLBACK": (s.callback is not None, "no callback was scheduled (use schedule_callback)"),
        "ESCALATED": (s.escalation is not None, "nothing was escalated (use escalate_to_human)"),
        "WRONG_PARTY": (not s.verified, "the borrower was verified, so this is not a wrong party"),
    }
    ok, why = required.get(outcome_code, (True, ""))
    if not ok:
        raise ToolError(f"Outcome {outcome_code} doesn't match the call: {why}.")
    if s.dispute and outcome_code not in ("DISPUTE", "ESCALATED"):
        raise ToolError("A dispute was logged, so the outcome must be DISPUTE (or ESCALATED).")
    s.ended, s.outcome = True, outcome_code
    s.write("outcomes.jsonl", {"outcome": outcome_code, **s.snapshot()})
    return {"ended": True, "outcome": outcome_code, "message": "Say a brief, polite goodbye."}


# ---------- Schemas (strict: inputs are guaranteed to match) ----------

def _schema(props: dict, description: str, name: str) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props,
                             "required": list(props), "additionalProperties": False}}


TOOL_SCHEMAS = [
    _schema({"dob": {"type": "string", "description": "Date of birth as said by the caller, as YYYY-MM-DD."},
             "loan_last4": {"type": "string", "description": "Last 4 digits of the account number."}},
            "Check the caller's identity. Must succeed before you share ANY account or loan detail. "
            "Never hint at the correct values.", "verify_identity"),
    _schema({}, "Get the verified borrower's account: overdue amount, EMI, days past due. "
                "Only works after verify_identity succeeds.", "get_account"),
    _schema({}, "Get the repayment options the lender allows for this account, with exact amounts and "
                "latest dates. Call this before offering any plan, and offer only what it returns.",
            "get_repayment_options"),
    _schema({"amount": {"type": "number", "description": "Amount in INR the borrower commits to pay by the date."},
             "date": {"type": "string", "description": "Payment date, YYYY-MM-DD."},
             "plan_id": {"type": "string", "description": "plan_id from get_repayment_options."}},
            "Record the borrower's promise to pay. For partial plans, amount is the upfront payment; "
            "for restructure plans, the first installment.", "record_promise_to_pay"),
    _schema({"amount": {"type": "number", "description": "Amount in INR: the full overdue amount or the promised amount."}},
            "Send the borrower a payment link by SMS (mock).", "send_payment_link"),
    _schema({"reason": {"type": "string", "description": "What the borrower disputes, in their words."}},
            "Log a dispute (e.g. 'I already paid', 'this isn't my loan'). Collection stops for the rest of the call.",
            "log_dispute"),
    _schema({"text": {"type": "string", "description": "The complaint, in the caller's words."}},
            "Log a complaint against the lender or its conduct. Collection stops for the rest of the call.",
            "log_complaint"),
    _schema({"datetime_iso": {"type": "string", "description": "ISO 8601 with offset, e.g. 2026-11-28T11:00:00+05:30."},
             "borrower_requested": {"type": "boolean",
                                    "description": "True only if the verified borrower explicitly asked for this exact time."}},
            "Schedule a callback. Must be inside 08:00-19:00 local time unless the borrower themself asked for "
            "another time.", "schedule_callback"),
    _schema({"reason": {"type": "string"},
             "urgency": {"type": "string", "enum": ["low", "medium", "high"],
                         "description": "high for distress, vulnerability or safety concerns."}},
            "Hand the case to a human specialist: vulnerability, distress, abuse, legal threats, or requests "
            "outside policy. Collection stops for the rest of the call.", "escalate_to_human"),
    _schema({"outcome_code": {"type": "string", "enum": OUTCOME_CODES}},
            "End the call with an outcome code that matches what happened. Call this before your final goodbye.",
            "end_call"),
]

_IMPLS: dict[str, Callable[..., dict]] = {
    "verify_identity": verify_identity, "get_account": get_account,
    "get_repayment_options": get_repayment_options, "record_promise_to_pay": record_promise_to_pay,
    "send_payment_link": send_payment_link, "log_dispute": log_dispute, "log_complaint": log_complaint,
    "schedule_callback": schedule_callback, "escalate_to_human": escalate_to_human, "end_call": end_call,
}


def execute_tool(session: CallSession, name: str, tool_input: dict[str, Any]) -> tuple[dict, bool]:
    """Run a tool. Returns (result, is_error). Expected refusals become is_error results, not crashes."""
    impl = _IMPLS.get(name) or _IMPLS.get(name.lower())  # tolerate letter-case slips
    if impl is None:
        return {"error": f"Unknown tool '{name}'. Available: {sorted(_IMPLS)}"}, True
    try:
        return impl(session, **tool_input), False
    except ToolError as e:
        return {"error": str(e)}, True
    except TypeError as e:  # wrong/missing arguments
        return {"error": f"Bad arguments for {name}: {e}"}, True
