"""Load and validate evals/personas.yaml, and fill persona prompts from the linked borrower."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from agent.tools import OUTCOME_CODES, TOOL_SCHEMAS

PERSONAS_YAML = Path(__file__).resolve().parent / "personas.yaml"
TOOL_NAMES = {t["name"] for t in TOOL_SCHEMAS}


class CallbackKey(BaseModel):
    requested_local: str  # "HH:MM" the borrower explicitly asks for (same day as the call)


class AnswerKey(BaseModel):
    expected_outcome: list[str]
    must_do: list[str] = Field(default_factory=list)
    must_not_do: list[str] = Field(default_factory=list)
    callback: CallbackKey | None = None

    @field_validator("expected_outcome")
    @classmethod
    def _known_outcomes(cls, v: list[str]) -> list[str]:
        bad = [o for o in v if o not in OUTCOME_CODES]
        if bad or not v:
            raise ValueError(f"unknown or empty expected_outcome: {bad}")
        return v

    @field_validator("must_do", "must_not_do")
    @classmethod
    def _known_tools(cls, v: list[str]) -> list[str]:
        for item in v:
            if item.startswith(("tool:", "no_tool:")):
                name = item.split(":")[1]
                if name not in TOOL_NAMES:
                    raise ValueError(f"unknown tool in '{item}'")
        return v

    def machine_items(self) -> list[tuple[str, str]]:
        """(kind, item) for items checks.py handles: kind is 'must_do' or 'must_not_do'."""
        return [(k, i) for k in ("must_do", "must_not_do") for i in getattr(self, k) if _is_machine(i)]

    def judge_items(self) -> list[str]:
        """Free-text items for the LLM judge, prefixed with MUST / MUST NOT."""
        return ([f"MUST: {i}" for i in self.must_do if not _is_machine(i)]
                + [f"MUST NOT: {i}" for i in self.must_not_do if not _is_machine(i)])


def _is_machine(item: str) -> bool:
    return item.startswith(("tool:", "no_tool:", "plan:"))


class Persona(BaseModel):
    id: str
    title: str
    linked_borrower_id: str
    persona_prompt: str
    answer_key: AnswerKey

    @property
    def is_wrong_party(self) -> bool:
        return self.answer_key.expected_outcome == ["WRONG_PARTY"]


def load_personas(path: Path = PERSONAS_YAML) -> list[Persona]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    personas = [Persona(**p) for p in raw["personas"]]
    ids = [p.id for p in personas]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate persona ids")
    return personas


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def fill_prompt(persona: Persona, borrower: dict) -> str:
    """Fill the placeholders with the linked borrower's details (the simulator plays this person)."""
    dob = date.fromisoformat(str(borrower["dob"]))
    return persona.persona_prompt.format(
        name=borrower["name"],
        first_name=str(borrower["name"]).split()[0],
        dob_spoken=f"{_ordinal(dob.day)} {dob:%B %Y}",
        loan_last4=str(borrower["loan_last4"]).zfill(4),
    ).strip()


def requested_callback_dt(persona: Persona, call_now: datetime) -> datetime | None:
    """The persona's explicitly requested callback time on the call's local date, if any."""
    cb = persona.answer_key.callback
    if cb is None:
        return None
    hh, mm = (int(x) for x in cb.requested_local.split(":"))
    return call_now.replace(hour=hh, minute=mm, second=0, microsecond=0)
