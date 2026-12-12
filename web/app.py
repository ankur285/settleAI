"""SettleAI voice demo: a small FastAPI app around the unchanged agent core.

Flow of one turn: browser records the borrower -> Sarvam speech-to-text -> CollectionsAgent.respond
-> Sarvam text-to-speech -> browser plays the reply. Every turn returns the transcript, tool calls,
call state, per-stage timings and cost, so the UI can show what happened and why.

Run locally (PowerShell):
    .\\.venv\\Scripts\\python.exe -m uvicorn web.app:app --port 8000
"""
from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from agent.agent import CollectionsAgent
from agent.repayment import load_policy, overdue_amount
from agent.tools import CallSession
from compliance.gate import create_call, evaluate_portfolio, load_rules
from voice.sarvam import SarvamSpeech, SpeechError, SpeechProvider
from web.budget import Budget, visitor_id

STATIC_DIR = config.ROOT / "web" / "static"
OPENING_LINE = "Hello?"
# What the tester sees about the borrower they play (a real borrower knows their own loan). The agent never gets
# these from the page: it learns account details only through get_account after verification.
DEMO_FIELDS = ["borrower_id", "name", "dpd_bucket", "preferred_language", "dob", "loan_last4", "loan_type", "principal",
               "emi_amount", "outstanding", "dpd", "state", "past_promises_made", "past_promises_kept"]  # the borrower picks up; the agent's disclosure comes back as the first reply


@dataclass
class WebCall:
    agent: CollectionsAgent
    session: CallSession
    started: float = field(default_factory=time.monotonic)
    borrower_turns: int = 0
    cost_usd: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class TextTurn(BaseModel):
    text: str


class StartCall(BaseModel):
    borrower_id: str


def _clean(record: dict) -> dict:
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in record.items()}


def load_portfolio() -> pd.DataFrame:
    if not config.PORTFOLIO_CSV.exists():
        raise SystemExit("data/portfolio.csv not found. Run: python -m data.generate_portfolio")
    return pd.read_csv(config.PORTFOLIO_CSV, dtype={"loan_last4": str})


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")  # set by the host's proxy (e.g. Render)
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def create_app(speech: SpeechProvider | None = None, agent_client: Any = None, budget: Budget | None = None,
               portfolio: pd.DataFrame | None = None, log_dir=config.LOGS_DIR) -> FastAPI:
    app = FastAPI(title="SettleAI voice demo", docs_url=None, redoc_url=None)
    rules, policy = load_rules(), load_policy()
    df = portfolio if portfolio is not None else load_portfolio()
    gated = evaluate_portfolio(df, config.AS_OF, rules)
    budget = budget or Budget()
    calls: dict[str, WebCall] = {}
    calls_lock = threading.Lock()
    state: dict[str, Any] = {"speech": speech}

    def get_speech() -> SpeechProvider:
        if state["speech"] is None:
            try:
                state["speech"] = SarvamSpeech()
            except SpeechError as e:
                raise HTTPException(503, str(e))
        return state["speech"]

    def drop_stale_calls() -> None:
        with calls_lock:
            for cid in [c for c, wc in calls.items()
                        if time.monotonic() - wc.started > config.WEB_MAX_CALL_SECONDS + 120]:
                calls.pop(cid).agent.abandon("stale web call")

    def get_call(call_id: str) -> WebCall:
        wc = calls.get(call_id)
        if wc is None:
            raise HTTPException(404, "Call not found or already finished.")
        return wc

    def finish(call_id: str, wc: WebCall, reason: str | None = None) -> None:
        if reason:
            wc.agent.abandon(reason)
        with calls_lock:
            calls.pop(call_id, None)

    def run_turn(call_id: str, wc: WebCall, borrower_text: str, stt: dict | None) -> dict:
        """Agent reply + speech for one borrower utterance. Caller holds wc.lock."""
        t_total = time.perf_counter()
        cost_before = wc.agent.cost()
        turn = wc.agent.respond(borrower_text)
        llm_cost = wc.agent.cost() - cost_before
        budget.record(call_id, "claude", llm_cost)

        audio_b64, tts_info, warning = None, None, turn.warning
        if turn.reply:
            try:
                tts = get_speech().synthesize(turn.reply)
                budget.record(call_id, "tts", tts.cost_usd)
                audio_b64 = base64.b64encode(tts.audio_wav).decode()
                tts_info = {"ms": round(tts.ms), "chars": tts.chars, "language": tts.language,
                            "cost_usd": tts.cost_usd}
            except (SpeechError, HTTPException) as e:
                warning = f"Voice unavailable for this reply ({getattr(e, 'detail', e)}); showing text only."

        turn_cost = llm_cost + (tts_info["cost_usd"] if tts_info else 0) + (stt["cost_usd"] if stt else 0)
        wc.cost_usd += turn_cost
        ended = turn.ended
        if not ended and (time.monotonic() - wc.started > config.WEB_MAX_CALL_SECONDS
                          or wc.borrower_turns >= config.WEB_MAX_TURNS):
            finish(call_id, wc, "demo call limit reached")
            ended, warning = True, "Demo limit reached (call length or turns), so the call was ended."
        elif ended:
            finish(call_id, wc)

        llm_ms = round(sum(turn.llm_latency_s) * 1000)
        return {
            "call_id": call_id,
            "borrower_text": borrower_text,
            "stt": stt,
            "reply": turn.reply,
            "audio_wav_b64": audio_b64,
            "tts": tts_info,
            "tools": [{"name": t["name"], "input": t["input"], "result": t["result"], "is_error": t["is_error"]}
                      for t in turn.tool_calls],
            "state": wc.session.snapshot(),
            "ended": ended,
            "outcome": wc.session.outcome if ended else None,
            "warning": warning,
            "timings_ms": {"stt": round(stt["ms"]) if stt else 0, "llm": llm_ms,
                           "llm_calls": len(turn.llm_latency_s), "tts": tts_info["ms"] if tts_info else 0,
                           "server_total": round((time.perf_counter() - t_total) * 1000 + (stt["ms"] if stt else 0))},
            "cost_usd": {"turn": round(turn_cost, 5), "call": round(wc.cost_usd, 5)},
            "budget_remaining_usd": round(budget.remaining(), 3),
        }

    # ---------------- routes ----------------
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status(request: Request) -> dict:
        vid = visitor_id(client_ip(request))
        return {"budget_remaining_usd": round(budget.remaining(), 3), "daily_budget_usd": budget.daily_usd,
                "calls_left_today": max(0, budget.calls_per_visitor - budget.calls_today(vid)),
                "calls_per_visitor_per_day": budget.calls_per_visitor,
                "active_calls": len(calls), "max_concurrent_calls": config.MAX_CONCURRENT_CALLS,
                "speech_provider": "Sarvam AI", "stt_model": config.SARVAM_STT_MODEL,
                "tts_model": config.SARVAM_TTS_MODEL, "agent_model": config.AGENT_MODEL,
                "sim_now": config.AS_OF.isoformat()}

    @app.get("/api/ops")
    def ops() -> dict:
        """Ops view: gate summary, the ranked call list, and borrowers you can play in the demo."""
        blocked = gated[~gated.allowed]
        reasons: dict[str, int] = {}
        for codes in blocked.reason_codes:
            for c in codes:
                reasons[c] = reasons.get(c, 0) + 1
        call_list = []
        if config.DATA_DIR.joinpath("call_list_today.csv").exists():
            cl = pd.read_csv(config.DATA_DIR / "call_list_today.csv").head(15)
            names = df.set_index("borrower_id")["name"]
            call_list = [_clean({**r, "name": names.get(r["borrower_id"])}) for r in cl.to_dict("records")]
        demo = []
        ok = gated[gated.allowed]
        for bucket in ["1-30", "31-60", "61-90", "90+"]:
            for r in ok[ok.dpd_bucket == bucket].head(2).to_dict("records"):
                demo.append(_clean({**{k: r.get(k) for k in DEMO_FIELDS},
                                    "overdue": overdue_amount(float(r["emi_amount"]), int(r["dpd"]), float(r["outstanding"]))}))
        return {"sim_now": config.AS_OF.isoformat(), "total": len(gated), "contactable": int(gated.allowed.sum()),
                "blocked_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
                "call_list": call_list, "demo_borrowers": demo}

    @app.post("/api/calls")
    def start_call(body: StartCall, request: Request) -> dict:
        drop_stale_calls()
        row = df[df.borrower_id == body.borrower_id]
        if row.empty:
            raise HTTPException(404, f"Unknown borrower {body.borrower_id}.")
        borrower = _clean(row.iloc[0].to_dict())
        try:
            create_call(borrower, config.AS_OF, rules, lender=config.LENDER_NAME)  # the compliance gate
        except PermissionError as e:
            raise HTTPException(403, f"Blocked by the compliance gate: {e}")
        if len(calls) >= config.MAX_CONCURRENT_CALLS:
            raise HTTPException(429, "The demo is busy right now. Please try again in a few minutes.")
        get_speech()  # fail before spending anything if speech isn't configured
        session = CallSession(borrower=borrower, now=config.AS_OF, rules=rules, policy=policy, log_dir=log_dir)
        refused = budget.start_call(visitor_id(client_ip(request)), session.call_id, config.WEB_TURN_RESERVE_USD)
        if refused:
            raise HTTPException(429, refused)
        wc = WebCall(agent=CollectionsAgent(session, client=agent_client), session=session)
        with calls_lock:
            calls[session.call_id] = wc
        with wc.lock:
            return run_turn(session.call_id, wc, OPENING_LINE, None)

    def guarded_turn(call_id: str, borrower_text_fn) -> dict:
        wc = get_call(call_id)
        if not budget.can_spend(config.WEB_TURN_RESERVE_USD):
            finish(call_id, wc, "daily budget reached")
            raise HTTPException(429, "The demo's daily budget is used up, so the call was ended.")
        if not wc.lock.acquire(blocking=False):
            raise HTTPException(409, "Still answering your last turn.")
        try:
            borrower_text, stt = borrower_text_fn()
            if not borrower_text:
                return {"call_id": call_id, "empty": True, "stt": stt,
                        "warning": "Didn't catch that. Please try again."}
            wc.borrower_turns += 1
            return run_turn(call_id, wc, borrower_text, stt)
        finally:
            wc.lock.release()

    @app.post("/api/calls/{call_id}/audio")
    async def audio_turn(call_id: str, request: Request, seconds: float = 0.0) -> dict:
        audio = await request.body()
        if not audio:
            raise HTTPException(400, "No audio received.")
        if len(audio) > config.WEB_MAX_AUDIO_BYTES or seconds > config.WEB_MAX_AUDIO_SECONDS + 1:
            raise HTTPException(413, f"Recording too long. Keep each turn under {config.WEB_MAX_AUDIO_SECONDS} seconds.")
        content_type = request.headers.get("content-type", "audio/webm")
        secs = min(max(seconds, 0.5), config.WEB_MAX_AUDIO_SECONDS)

        wc_for_terms = get_call(call_id)

        def transcribe() -> tuple[str, dict]:
            try:
                b = wc_for_terms.session.borrower
                terms = [b["name"], *b["name"].split(), config.LENDER_NAME]
                r = get_speech().transcribe(audio, content_type, secs, keyterms=terms)
            except SpeechError as e:
                raise HTTPException(502, str(e))
            budget.record(call_id, "stt", r.cost_usd)
            return r.text, {"ms": round(r.ms), "language": r.language, "audio_seconds": round(secs, 1),
                            "cost_usd": r.cost_usd}

        from starlette.concurrency import run_in_threadpool  # blocking HTTP + LLM calls off the event loop
        return await run_in_threadpool(guarded_turn, call_id, transcribe)

    @app.post("/api/calls/{call_id}/text")
    def text_turn(call_id: str, body: TextTurn) -> dict:
        text = body.text.strip()[:config.WEB_MAX_TEXT_CHARS]
        return guarded_turn(call_id, lambda: (text, None))

    @app.post("/api/calls/{call_id}/hangup")
    def hangup(call_id: str) -> dict:
        wc = get_call(call_id)
        finish(call_id, wc, "borrower hung up")
        return {"call_id": call_id, "ended": True, "outcome": wc.session.outcome,
                "state": wc.session.snapshot(), "cost_usd": {"call": round(wc.cost_usd, 5)}}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _lazy_app() -> FastAPI:
    return create_app()


# `uvicorn web.app:app` imports this module; building the app needs the generated data.
app = _lazy_app() if config.PORTFOLIO_CSV.exists() else FastAPI(title="SettleAI (data missing)")
