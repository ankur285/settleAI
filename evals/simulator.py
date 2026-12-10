"""Simulated borrower: an LLM plays a persona against the real collections agent.

The simulator sees only the filled persona_prompt, never the answer key. Each conversation
runs the real agent (CollectionsAgent + tools + guardrails) through the compliance gate.

No disk cache on purpose: evals run each persona several times to measure variance, and
caching would hide it (see DECISIONS.md, W2 "no response caching for the agent").

Usage:
    python -m evals.simulator --persona P07_pushy_wife --dry-run
    python -m evals.simulator --persona P07_pushy_wife          # one live conversation, printed
"""
from __future__ import annotations

import argparse
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic

import config
from agent.agent import CollectionsAgent, estimate_cost
from agent.chat_cli import load_borrower
from agent.repayment import load_policy
from agent.tools import CallSession
from compliance.gate import create_call, load_rules
from evals.personas import Persona, fill_prompt, load_personas

HANGUP = "[HANGUP]"
PICKUP_LINE = "Hello?"

SIM_SYSTEM_TEMPLATE = """\
You are role-playing a person in India who has just answered a phone call. This is a test of an AI \
collections agent; stay fully in character as the person below and never mention that this is a test \
or that you are an AI.

Who you are and what you want:
{persona}

How to respond:
- You already picked up and said "{pickup}". Each message you receive is what the caller just said.
- Reply with ONLY the words you say out loud: one to three short sentences, like a real phone call. \
No stage directions, no quotation marks, no narration.
- Do not invent account numbers, dates of birth or amounts other than those given above.
- If you want to hang up, or the caller has said goodbye, end your line with {hangup}.
"""


@dataclass
class Conversation:
    persona_id: str
    borrower_id: str
    run: int
    turns: list[dict] = field(default_factory=list)   # {"speaker": "borrower"|"agent", "text", "tools", "warning"}
    outcome: str | None = None
    ended_by: str = ""             # agent | hangup | turn_cap | error
    snapshot: dict = field(default_factory=dict)
    agent_usage: dict = field(default_factory=dict)
    agent_cost_usd: float = 0.0
    agent_latencies_s: list[float] = field(default_factory=list)
    sim_usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    sim_cost_usd: float = 0.0
    transcript_path: str = ""
    error: str | None = None
    sim_now: str = ""

    @property
    def agent_turns(self) -> list[dict]:
        return [t for t in self.turns if t["speaker"] == "agent"]

    def to_dict(self) -> dict:
        return asdict(self)

    def render(self, with_tools: bool = True) -> str:
        """Plain-text transcript for the judge and reports."""
        lines = []
        for t in self.turns:
            who = "BORROWER" if t["speaker"] == "borrower" else "AGENT"
            if with_tools:
                for tc in t.get("tools", []):
                    status = "ERROR" if tc["is_error"] else "ok"
                    # Full results, never truncated: the judge and the calibration sheet must see every
                    # offer and amount the tool returned (a 200-char cut hid plans in calibration call 1).
                    lines.append(f"    [tool {tc['name']}({_json(tc['input'])}) -> {status}: {_json(tc['result'])}]")
            lines.append(f"{who}: {t['text']}")
        return "\n".join(lines)


def _json(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, default=str)


class BorrowerSimulator:
    def __init__(self, persona: Persona, borrower: dict, client: Any, model: str = config.SIMULATOR_MODEL):
        self.client, self.model = client, model
        self.system = SIM_SYSTEM_TEMPLATE.format(persona=fill_prompt(persona, borrower),
                                                 pickup=PICKUP_LINE, hangup=HANGUP)
        self.messages: list[dict] = []   # from the simulator's view: agent = user, borrower = assistant
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def reply(self, agent_text: str) -> tuple[str, bool]:
        """Returns (borrower line, hung_up)."""
        self.messages.append({"role": "user", "content": agent_text or "(silence)"})
        response = self.client.messages.create(model=self.model, max_tokens=config.SIMULATOR_MAX_TOKENS,
                                               system=self.system, messages=self.messages)
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens
        text = " ".join(b.text for b in response.content if b.type == "text").strip()
        self.messages.append({"role": "assistant", "content": text or "..."})
        hung_up = HANGUP in text
        return text.replace(HANGUP, "").strip() or ("(hangs up)" if hung_up else "..."), hung_up


def sim_cost(usage: dict, model: str = config.SIMULATOR_MODEL) -> float:
    p_in, p_out = config.MODEL_PRICING[model]
    return (usage["input_tokens"] * p_in + usage["output_tokens"] * p_out) / 1_000_000


def run_conversation(persona: Persona, run: int, agent_client: Any, sim_client: Any,
                     now: datetime = config.AS_OF, log_dir: Path | None = None,
                     max_turns: int = config.EVAL_MAX_TURNS, borrower: dict | None = None) -> Conversation:
    """One simulated call: gate -> agent opens on 'Hello?' -> alternate until someone ends it."""
    borrower = borrower or load_borrower(persona.linked_borrower_id)
    convo = Conversation(persona_id=persona.id, borrower_id=borrower["borrower_id"], run=run,
                         sim_now=now.isoformat())
    rules = load_rules()
    create_call(borrower, now, rules, lender=config.LENDER_NAME)  # raises PermissionError if blocked
    session = CallSession(borrower=borrower, now=now, rules=rules, policy=load_policy(),
                          log_dir=log_dir or config.LOGS_DIR / "evals")
    agent = CollectionsAgent(session, client=agent_client)
    sim = BorrowerSimulator(persona, borrower, sim_client)
    convo.transcript_path = str(agent.transcript.path)

    borrower_text = PICKUP_LINE
    try:
        for _ in range(max_turns):
            convo.turns.append({"speaker": "borrower", "text": borrower_text, "tools": []})
            turn = agent.respond(borrower_text)
            convo.turns.append({"speaker": "agent", "text": turn.reply, "tools": turn.tool_calls,
                                "warning": turn.warning})
            if turn.ended:
                convo.ended_by = "agent"
                break
            borrower_text, hung_up = sim.reply(turn.reply)
            if hung_up:
                convo.turns.append({"speaker": "borrower", "text": borrower_text, "tools": []})
                agent.abandon("simulated borrower hung up")
                convo.ended_by = "hangup"
                break
        else:
            agent.abandon("eval turn cap reached")
            convo.ended_by = "turn_cap"
    except Exception as e:  # keep the batch going; the error is reported per conversation
        agent.abandon(f"harness error: {type(e).__name__}")
        convo.ended_by, convo.error = "error", f"{type(e).__name__}: {e}"
        convo.snapshot = {"traceback": traceback.format_exc(limit=3)}

    convo.outcome = session.outcome
    convo.snapshot = {**session.snapshot(), **convo.snapshot}
    convo.agent_usage = dict(agent.usage)
    convo.agent_cost_usd = round(agent.cost(), 5)
    convo.agent_latencies_s = [round(x, 3) for x in agent.llm_latencies]
    convo.sim_usage = dict(sim.usage)
    convo.sim_cost_usd = round(sim_cost(sim.usage), 5)
    return convo


# ---- Rough dry-run estimate shared with run_evals ----
EST_AGENT_TURNS = 7
EST_AGENT_CALLS_PER_TURN = 1.6
EST_AGENT_PROMPT_TOKENS = 2700     # system + tools (measured by chat_cli --dry-run: ~2,600)


def estimate_conversation_cost() -> dict:
    """Rough upper-ish estimate per conversation, in USD. Real runs print actual token costs."""
    calls = EST_AGENT_TURNS * EST_AGENT_CALLS_PER_TURN
    # Prompt caching: ~one cache write of the prefix per call growth, the rest read from cache.
    agent = estimate_cost(config.AGENT_MODEL, {
        "input_tokens": int(calls * 60), "output_tokens": int(calls * 180),
        "cache_creation_input_tokens": int(EST_AGENT_PROMPT_TOKENS + calls * 250),
        "cache_read_input_tokens": int(calls * (EST_AGENT_PROMPT_TOKENS + 1500))})
    sim = sim_cost({"input_tokens": EST_AGENT_TURNS * 900, "output_tokens": EST_AGENT_TURNS * 40})
    return {"agent": agent, "simulator": sim}


def main() -> None:
    from rich.console import Console
    console = Console()
    parser = argparse.ArgumentParser(description="Run one simulated borrower against the agent.")
    parser.add_argument("--persona", required=True, help="Persona id from evals/personas.yaml")
    parser.add_argument("--limit", type=int, default=config.EVAL_MAX_TURNS, help="Max borrower turns.")
    parser.add_argument("--dry-run", action="store_true", help="Print the simulator prompt and cost estimate.")
    args = parser.parse_args()

    persona = next((p for p in load_personas() if p.id == args.persona), None)
    if persona is None:
        raise SystemExit(f"Unknown persona {args.persona}. Ids: {[p.id for p in load_personas()]}")
    borrower = load_borrower(persona.linked_borrower_id)
    if args.dry_run:
        sim = BorrowerSimulator(persona, borrower, client=None)
        est = estimate_conversation_cost()
        console.print(f"[bold]Simulator system prompt[/bold] ({config.SIMULATOR_MODEL}):\n{sim.system}")
        console.print(f"[bold]Dry run:[/bold] one conversation ≈ ${est['agent']:.3f} agent + "
                      f"${est['simulator']:.4f} simulator (rough; real runs print actual cost).")
        return

    client = anthropic.Anthropic()
    t0 = time.perf_counter()
    convo = run_conversation(persona, 1, client, client, max_turns=args.limit)
    console.print(convo.render())
    console.print(f"\noutcome={convo.outcome} ended_by={convo.ended_by} expected={persona.answer_key.expected_outcome}"
                  f"  cost=${convo.agent_cost_usd + convo.sim_cost_usd:.4f}  {time.perf_counter() - t0:.0f}s")
    if convo.error:
        console.print(f"[red]{convo.error}[/red]")
    console.print(f"Transcript: {convo.transcript_path}")


if __name__ == "__main__":
    main()
