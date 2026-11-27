"""Deterministic contact-compliance gate. No LLM is involved in these decisions.

    can_contact(borrower, now, rules) -> Decision(allowed, reason_codes)

All blocking reasons are collected (no short-circuit), so reports can show the
full picture for each borrower. Rules come from policy/compliance_rules.yaml.

CLI (PowerShell):
    .\\.venv\\Scripts\\python.exe -m compliance.gate
    .\\.venv\\Scripts\\python.exe -m compliance.gate --now 2026-11-27T19:30:00+05:30
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, field_validator
from rich.console import Console
from rich.table import Table

import config

RULES_PATH = config.POLICY_DIR / "compliance_rules.yaml"

OUTSIDE_WINDOW = "OUTSIDE_WINDOW"
FREQ_CAP_DAY = "FREQ_CAP_DAY"
FREQ_CAP_WEEK = "FREQ_CAP_WEEK"


# ---------- Schemas ----------

class CallingWindow(BaseModel):
    start: time
    end: time  # exclusive


class RequestedCallback(BaseModel):
    tolerance_minutes: int
    exempt_from_frequency_caps: bool


class FrequencyCaps(BaseModel):
    max_attempts_per_day: int
    max_attempts_per_7d: int


class CallRecording(BaseModel):
    required: bool
    disclosure_line: str


class Verification(BaseModel):
    max_attempts: int


class CallbackRules(BaseModel):
    max_days_ahead: int


class Rules(BaseModel):
    version: int
    calling_window: CallingWindow
    requested_callback: RequestedCallback
    frequency_caps: FrequencyCaps
    blocking_flags: dict[str, str]  # borrower field -> reason code
    verification: Verification
    callback: CallbackRules
    call_recording: CallRecording


class Borrower(BaseModel):
    """The subset of portfolio fields the gate needs. Extra columns are ignored."""
    model_config = ConfigDict(extra="ignore")

    borrower_id: str
    timezone: str
    open_complaint: bool
    dispute_flag: bool
    do_not_contact: bool
    legal_hold: bool
    requested_callback_time: Optional[datetime] = None
    contact_attempts_today: int
    contact_attempts_7d: int

    @field_validator("requested_callback_time", mode="before")
    @classmethod
    def _nan_to_none(cls, v: Any) -> Any:
        # pandas reads empty CSV cells as NaN; treat that as "no request".
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            return None
        return v

    def flag(self, name: str) -> bool:
        if name not in type(self).model_fields:
            raise KeyError(f"blocking_flags references unknown borrower field '{name}'")
        return bool(getattr(self, name))


class Decision(BaseModel):
    allowed: bool
    reason_codes: list[str]


class Call(BaseModel):
    """A call that has passed the gate. Recording is mandatory: the type only accepts True."""
    borrower_id: str
    started_at: datetime
    call_recorded: Literal[True]
    disclosure_line: str


# ---------- Rules loading ----------

def load_rules(path: Path = RULES_PATH) -> Rules:
    if not path.exists():
        raise FileNotFoundError(f"Compliance rules not found at {path}")
    return Rules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ---------- Individual checks (pure functions) ----------

def _local(now: datetime, tz: str) -> datetime:
    if now.tzinfo is None:
        raise ValueError("`now` must be timezone-aware (e.g. 2026-11-27T10:00:00+05:30)")
    return now.astimezone(ZoneInfo(tz))


def in_calling_window(local_now: datetime, window: CallingWindow) -> bool:
    return window.start <= local_now.time().replace(tzinfo=None) < window.end


def is_requested_callback_time(b: Borrower, now: datetime, rc: RequestedCallback) -> bool:
    if b.requested_callback_time is None:
        return False
    return abs(now - b.requested_callback_time) <= timedelta(minutes=rc.tolerance_minutes)


def frequency_blocks(b: Borrower, caps: FrequencyCaps) -> list[str]:
    codes = []
    if b.contact_attempts_today >= caps.max_attempts_per_day:
        codes.append(FREQ_CAP_DAY)
    if b.contact_attempts_7d >= caps.max_attempts_per_7d:
        codes.append(FREQ_CAP_WEEK)
    return codes


# ---------- Public API ----------

def can_contact(borrower: Borrower | dict, now: datetime, rules: Rules) -> Decision:
    b = borrower if isinstance(borrower, Borrower) else Borrower.model_validate(borrower)
    local_now = _local(now, b.timezone)
    codes: list[str] = []

    # Status flags always block, even if the borrower asked for a callback.
    codes += [code for field, code in rules.blocking_flags.items() if b.flag(field)]

    requested = is_requested_callback_time(b, now, rules.requested_callback)
    if not requested and not in_calling_window(local_now, rules.calling_window):
        codes.append(OUTSIDE_WINDOW)

    if not (requested and rules.requested_callback.exempt_from_frequency_caps):
        codes += frequency_blocks(b, rules.frequency_caps)

    return Decision(allowed=not codes, reason_codes=codes)


def create_call(borrower: Borrower | dict, now: datetime, rules: Rules, lender: str) -> Call:
    """Open a (mock) call record. Raises if the gate blocks it."""
    b = borrower if isinstance(borrower, Borrower) else Borrower.model_validate(borrower)
    decision = can_contact(b, now, rules)
    if not decision.allowed:
        raise PermissionError(f"Contact blocked for {b.borrower_id}: {decision.reason_codes}")
    if not rules.call_recording.required:
        raise ValueError("Rules must require call recording; refusing to create an unrecorded call")
    return Call(
        borrower_id=b.borrower_id,
        started_at=now,
        call_recorded=True,
        disclosure_line=rules.call_recording.disclosure_line.format(lender=lender),
    )


def evaluate_portfolio(portfolio: pd.DataFrame, now: datetime, rules: Rules) -> pd.DataFrame:
    """Add `allowed` and `reason_codes` columns to a copy of the portfolio."""
    decisions = [can_contact(row, now, rules) for row in portfolio.to_dict("records")]
    out = portfolio.copy()
    out["allowed"] = [d.allowed for d in decisions]
    out["reason_codes"] = [d.reason_codes for d in decisions]
    return out


# ---------- CLI ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="How many borrowers can be contacted right now?")
    parser.add_argument("--now", type=datetime.fromisoformat, default=config.AS_OF,
                        help="ISO datetime with offset. Defaults to the synthetic world's AS_OF.")
    parser.add_argument("--portfolio", type=Path, default=config.PORTFOLIO_CSV)
    args = parser.parse_args()

    if not args.portfolio.exists():
        raise SystemExit(f"{args.portfolio} not found. Run: .\\.venv\\Scripts\\python.exe -m data.generate_portfolio")

    rules = load_rules()
    result = evaluate_portfolio(pd.read_csv(args.portfolio), args.now, rules)
    console = Console()

    n, n_ok = len(result), int(result.allowed.sum())
    console.print(f"\n[bold]now =[/bold] {args.now.isoformat()}")
    console.print(f"[bold]Contactable:[/bold] {n_ok} / {n} ({n_ok / n:.0%})   [bold]Blocked:[/bold] {n - n_ok}")

    blocked = result[~result.allowed]
    any_reason = Counter(code for codes in blocked.reason_codes for code in codes)
    only_reason = Counter(codes[0] for codes in blocked.reason_codes if len(codes) == 1)

    t = Table(title="Block reasons (a borrower can have several)")
    t.add_column("reason code"); t.add_column("borrowers", justify="right"); t.add_column("sole reason", justify="right")
    for code, count in any_reason.most_common():
        t.add_row(code, str(count), str(only_reason.get(code, 0)))
    t.add_row("[dim]multiple reasons[/dim]", str(int((blocked.reason_codes.str.len() > 1).sum())), "")
    console.print(t)


if __name__ == "__main__":
    main()
