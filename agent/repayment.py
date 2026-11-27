"""Repayment policy: load allowed plans, compute concrete offers, validate promises.

Pure functions only. The agent never sees this file; it sees what get_repayment_options returns.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Literal, Union

import yaml
from pydantic import BaseModel, Field, TypeAdapter

import config

POLICY_PATH = config.POLICY_DIR / "repayment_policy.yaml"
AMOUNT_TOLERANCE_INR = 1  # rounding slack when the agent repeats an amount back


class FullPlan(BaseModel):
    id: str
    type: Literal["full"]
    pay_within_days: int


class PartialPlan(BaseModel):
    id: str
    type: Literal["partial"]
    min_upfront_pct: float
    upfront_within_days: int
    rest_within_days: int


class RestructurePlan(BaseModel):
    id: str
    type: Literal["restructure"]
    installments: int
    first_within_days: int
    interval_days: int


# Unknown plan types (e.g. "settlement") fail validation on load. That is intentional.
Plan = Annotated[Union[FullPlan, PartialPlan, RestructurePlan], Field(discriminator="type")]


class RepaymentPolicy(BaseModel):
    version: int
    buckets: dict[str, list[Plan]]


class PolicyViolation(ValueError):
    """A promise that doesn't fit the policy. The message is shown to the agent."""


def load_policy(path: Path = POLICY_PATH) -> RepaymentPolicy:
    if not path.exists():
        raise FileNotFoundError(f"Repayment policy not found at {path}")
    return TypeAdapter(RepaymentPolicy).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))


def overdue_amount(emi: float, dpd: int, outstanding: float) -> int:
    """Missed EMIs so far (at least one), capped at the total outstanding."""
    missed = max(1, round(dpd / 30))
    return int(min(emi * missed, outstanding))


def plans_for_bucket(policy: RepaymentPolicy, bucket: str) -> list[Plan]:
    if bucket not in policy.buckets:
        raise KeyError(f"No repayment plans defined for DPD bucket '{bucket}'")
    return policy.buckets[bucket]


def describe_offer(plan: Plan, overdue: int, today: date) -> dict:
    """Concrete, speakable offer with exact amounts and latest dates."""
    if isinstance(plan, FullPlan):
        return {"plan_id": plan.id, "type": "full", "amount": overdue,
                "pay_by": (today + timedelta(days=plan.pay_within_days)).isoformat(),
                "summary": f"Pay the full overdue amount of INR {overdue:,}."}
    if isinstance(plan, PartialPlan):
        min_up = math.ceil(overdue * plan.min_upfront_pct / 100)
        return {"plan_id": plan.id, "type": "partial", "min_upfront_amount": min_up,
                "upfront_by": (today + timedelta(days=plan.upfront_within_days)).isoformat(),
                "rest_by": (today + timedelta(days=plan.rest_within_days)).isoformat(),
                "summary": f"Pay at least INR {min_up:,} now and the rest of INR {overdue:,} later."}
    installment = math.ceil(overdue / plan.installments)
    first = today + timedelta(days=plan.first_within_days)
    schedule = [(first + timedelta(days=i * plan.interval_days)).isoformat() for i in range(plan.installments)]
    return {"plan_id": plan.id, "type": "restructure", "installments": plan.installments,
            "installment_amount": installment, "first_due_by": first.isoformat(), "schedule": schedule,
            "summary": f"Split the overdue INR {overdue:,} into {plan.installments} payments of INR {installment:,}."}


def validate_promise(plan: Plan, overdue: int, today: date, amount: float, pay_date: str) -> dict:
    """Return a promise record, or raise PolicyViolation with a message the agent can act on."""
    try:
        when = date.fromisoformat(pay_date)
    except ValueError:
        raise PolicyViolation(f"date must be YYYY-MM-DD, got '{pay_date}'")
    if when < today:
        raise PolicyViolation(f"date {pay_date} is in the past")

    offer = describe_offer(plan, overdue, today)
    if isinstance(plan, FullPlan):
        latest, ok = offer["pay_by"], abs(amount - overdue) <= AMOUNT_TOLERANCE_INR
        if not ok:
            raise PolicyViolation(f"plan {plan.id} requires the full overdue amount INR {overdue:,}")
    elif isinstance(plan, PartialPlan):
        latest = offer["upfront_by"]
        if not offer["min_upfront_amount"] <= amount < overdue:
            raise PolicyViolation(f"plan {plan.id} upfront amount must be at least INR "
                                  f"{offer['min_upfront_amount']:,} and less than INR {overdue:,}")
    else:
        latest = offer["first_due_by"]
        if abs(amount - offer["installment_amount"]) > AMOUNT_TOLERANCE_INR:
            raise PolicyViolation(f"plan {plan.id} installment amount is INR {offer['installment_amount']:,}")

    if when > date.fromisoformat(latest):
        raise PolicyViolation(f"plan {plan.id} payment must be on or before {latest}")

    record = {"plan_id": plan.id, "type": plan.type, "amount": int(round(amount)), "date": when.isoformat()}
    if isinstance(plan, PartialPlan):
        record.update(remaining_amount=overdue - int(round(amount)), remaining_by=offer["rest_by"])
    if isinstance(plan, RestructurePlan):
        record.update(schedule=offer["schedule"])
    return record
