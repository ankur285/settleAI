"""Collections agent core: a manual Anthropic tool-use loop.

Transport-independent: respond(text) -> AgentTurn. No printing or input() here, so the
same core can sit behind the terminal now and a voice pipeline later.

Every borrower message, LLM call (timing + tokens), tool call and agent reply is appended
to a JSONL transcript in logs/transcripts/.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic

import config
from agent.prompts import build_system_prompt
from agent.tools import TOOL_SCHEMAS, CallSession, execute_tool, outcome_from_state

FALLBACK_BETA = "server-side-fallback-2026-07-01"
SAFE_EXIT_LINE = "I'm sorry, I'm not able to continue this call right now. Someone from our team will get in touch. Goodbye."


@dataclass
class AgentTurn:
    reply: str
    tool_calls: list[dict] = field(default_factory=list)
    ended: bool = False
    llm_latency_s: list[float] = field(default_factory=list)  # one entry per API call this turn
    warning: str | None = None


def estimate_cost(model: str, usage: dict) -> float:
    """USD estimate from token usage, including prompt-cache reads/writes."""
    if model not in config.MODEL_PRICING:
        raise KeyError(f"No pricing for {model} in config.MODEL_PRICING")
    p_in, p_out = config.MODEL_PRICING[model]
    p_read, p_write = config.CACHE_PRICING.get(model, (p_in, p_in))
    return (usage.get("input_tokens", 0) * p_in + usage.get("output_tokens", 0) * p_out
            + usage.get("cache_read_input_tokens", 0) * p_read
            + usage.get("cache_creation_input_tokens", 0) * p_write) / 1_000_000


def _block_to_dict(block: Any) -> dict:
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    return dict(vars(block))


class Transcript:
    """Append-only JSONL log for one call."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data: Any) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "event": event, **data}, default=str) + "\n")


class CollectionsAgent:
    def __init__(self, session: CallSession, client: Any = None, model: str = config.AGENT_MODEL,
                 effort: str = config.AGENT_EFFORT, transcript_dir: Path | None = None):
        self.session = session
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.system_prompt = build_system_prompt(
            session.borrower, session.lender, session.now,
            session.rules.call_recording.disclosure_line.format(lender=session.lender))
        self.messages: list[dict] = []   # append-only: never edit earlier entries
        self.turns = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.llm_latencies: list[float] = []
        self.transcript = Transcript((transcript_dir or session.log_dir / "transcripts") / f"{session.call_id}.jsonl")
        self.transcript.log("call_start", call_id=session.call_id, borrower_id=session.borrower["borrower_id"],
                            model=model, effort=effort, sim_now=session.now.isoformat(),
                            call_recorded=True, system_prompt=self.system_prompt,
                            system_prompt_sha=hashlib.sha256(self.system_prompt.encode()).hexdigest()[:12])

    # ---- one LLM request ----
    def _call_llm(self, step: int) -> Any:
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=config.AGENT_MAX_TOKENS,
            system=self.system_prompt,
            tools=TOOL_SCHEMAS,
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # cache the growing conversation prefix
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        latency = time.perf_counter() - t0
        u = response.usage
        usage = {k: int(getattr(u, k, 0) or 0) for k in self.usage}
        for k, v in usage.items():
            self.usage[k] += v
        self.llm_latencies.append(latency)
        self.transcript.log("llm_call", turn=self.turns, step=step, latency_s=round(latency, 3),
                            stop_reason=response.stop_reason, usage=usage,
                            served_by=getattr(response, "model", self.model),
                            request_id=getattr(response, "_request_id", None))
        return response, latency

    # ---- one agent turn: borrower speaks, agent may call tools, agent replies ----
    def respond(self, borrower_text: str) -> AgentTurn:
        if self.session.ended:
            return AgentTurn(reply="", ended=True, warning="call already ended")
        if self.turns >= config.MAX_AGENT_TURNS:
            return self._force_end("max agent turns reached")

        self.turns += 1
        self.transcript.log("borrower_message", turn=self.turns, text=borrower_text)
        self.messages.append({"role": "user", "content": borrower_text})
        turn = AgentTurn(reply="")
        spoken: list[str] = []

        for step in range(1, config.MAX_TOOL_STEPS_PER_TURN + 1):
            response, latency = self._call_llm(step)
            turn.llm_latency_s.append(latency)
            # Append the full content (thinking + text + tool_use blocks) unchanged.
            self.messages.append({"role": "assistant", "content": response.content})
            spoken += [b.text for b in response.content if b.type == "text" and b.text.strip()]

            if response.stop_reason == "refusal":
                self.transcript.log("refusal", stop_details=_block_to_dict(response.stop_details)
                                    if getattr(response, "stop_details", None) else None)
                return self._force_end("model refusal", turn)
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                if response.stop_reason == "max_tokens":
                    turn.warning = "reply cut off at max_tokens"
                break

            results = []
            for block in (b for b in response.content if b.type == "tool_use"):
                t0 = time.perf_counter()
                result, is_error = execute_tool(self.session, block.name, block.input)
                record = {"name": block.name, "input": block.input, "result": result, "is_error": is_error,
                          "ms": round((time.perf_counter() - t0) * 1000, 2)}
                turn.tool_calls.append(record)
                self.transcript.log("tool_call", turn=self.turns, step=step, **record)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(result), "is_error": is_error})
            # All results for this step go back in ONE user message.
            self.messages.append({"role": "user", "content": results})
        else:
            turn.warning = f"stopped after {config.MAX_TOOL_STEPS_PER_TURN} tool steps in one turn"

        turn.reply = " ".join(spoken).strip()
        turn.ended = self.session.ended
        self.transcript.log("agent_message", turn=self.turns, text=turn.reply,
                            tools=[t["name"] for t in turn.tool_calls], warning=turn.warning)
        if turn.ended:
            self._log_end()
        return turn

    def _force_end(self, reason: str, turn: AgentTurn | None = None) -> AgentTurn:
        turn = turn or AgentTurn(reply="")
        if not self.session.ended:
            self.session.ended, self.session.outcome = True, "NO_RESOLUTION"
        turn.reply, turn.ended, turn.warning = SAFE_EXIT_LINE, True, reason
        self.transcript.log("agent_message", turn=self.turns, text=turn.reply, warning=reason)
        self._log_end(forced=reason)
        return turn

    def abandon(self, reason: str = "borrower hung up") -> None:
        """Front-end ended the call (e.g. borrower hung up, tester typed /quit). The outcome comes from
        what already happened on the call, so a recorded promise still counts as PTP."""
        if not self.session.ended:
            self.session.ended, self.session.outcome = True, outcome_from_state(self.session)
            self._log_end(forced=reason)

    def _log_end(self, forced: str | None = None) -> None:
        self.transcript.log("call_end", outcome=self.session.outcome, forced=forced, turns=self.turns,
                            usage=self.usage, cost_usd=round(self.cost(), 5), state=self.session.snapshot())

    def cost(self) -> float:
        return estimate_cost(self.model, self.usage)
