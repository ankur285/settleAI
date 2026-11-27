"""Play the borrower in the terminal while the agent calls you.

The compliance gate runs before the call connects; a blocked borrower can't be called.
Tool calls are shown inline (dimmed) so you can watch the guardrails work.

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe -m agent.chat_cli --suggest
    .\\.venv\\Scripts\\python.exe -m agent.chat_cli --borrower B0007 --dry-run
    .\\.venv\\Scripts\\python.exe -m agent.chat_cli --borrower B0007
In the chat: type what the borrower says. /state shows call state, /quit hangs up.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from rich.console import Console

import config
from agent.agent import CollectionsAgent, estimate_cost
from agent.repayment import load_policy
from agent.tools import TOOL_SCHEMAS, CallSession
from compliance.gate import create_call, evaluate_portfolio, load_rules

console = Console()


def load_borrower(borrower_id: str) -> dict:
    if not config.PORTFOLIO_CSV.exists():
        raise SystemExit("portfolio.csv not found. Run: .\\.venv\\Scripts\\python.exe -m data.generate_portfolio")
    df = pd.read_csv(config.PORTFOLIO_CSV, dtype={"loan_last4": str})
    row = df[df.borrower_id == borrower_id]
    if row.empty:
        raise SystemExit(f"Borrower {borrower_id} not found in {config.PORTFOLIO_CSV}")
    record = row.iloc[0].to_dict()
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in record.items()}


def suggest(now: datetime) -> None:
    """Print a few contactable borrowers per bucket, with their verification answers for the tester."""
    df = pd.read_csv(config.PORTFOLIO_CSV, dtype={"loan_last4": str})
    ok = evaluate_portfolio(df, now, load_rules())
    ok = ok[ok.allowed]
    console.print(f"[bold]Contactable borrowers at {now:%Y-%m-%d %H:%M}[/bold] (you'll need dob + loan_last4 to verify)")
    for bucket in ["1-30", "31-60", "61-90", "90+"]:
        for r in ok[ok.dpd_bucket == bucket].head(2).itertuples():
            console.print(f"  {r.borrower_id}  {bucket:>5}  {r.preferred_language:<8} {r.name:<24} "
                          f"dob={r.dob}  last4={r.loan_last4}")


def show_tools(turn) -> None:
    for t in turn.tool_calls:
        flag = "[red]x[/red]" if t["is_error"] else "[green]ok[/green]"
        console.print(f"  [dim]tool {t['name']}({json.dumps(t['input'], ensure_ascii=False)}) {flag} "
                      f"-> {json.dumps(t['result'], ensure_ascii=False)[:220]}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the collections agent as the borrower.")
    parser.add_argument("--borrower", help="Borrower id, e.g. B0007")
    parser.add_argument("--now", type=datetime.fromisoformat, default=config.AS_OF,
                        help="Simulated call time (ISO with offset). Default: AS_OF.")
    parser.add_argument("--effort", default=config.AGENT_EFFORT, choices=["low", "medium", "high"])
    parser.add_argument("--limit", type=int, default=config.MAX_AGENT_TURNS, help="Max agent turns this call.")
    parser.add_argument("--dry-run", action="store_true", help="Show the system prompt and cost estimate; no API calls.")
    parser.add_argument("--suggest", action="store_true", help="List contactable borrowers to try.")
    args = parser.parse_args()

    if args.suggest:
        return suggest(args.now)
    if not args.borrower:
        parser.error("--borrower is required (or use --suggest)")
    config.MAX_AGENT_TURNS = args.limit

    borrower = load_borrower(args.borrower)
    rules = load_rules()
    try:
        call = create_call(borrower, args.now, rules, lender=config.LENDER_NAME)  # the compliance gate
    except PermissionError as e:
        raise SystemExit(f"Call blocked by compliance gate: {e}. Try another borrower or --now.")

    session = CallSession(borrower=borrower, now=args.now, rules=rules, policy=load_policy())

    if args.dry_run:
        from agent.prompts import build_system_prompt
        prompt = build_system_prompt(borrower, session.lender, args.now, call.disclosure_line)
        est_in = int((len(prompt) + len(json.dumps(TOOL_SCHEMAS))) / 3.5)
        per_turn = estimate_cost(config.AGENT_MODEL, {"input_tokens": est_in + 500, "output_tokens": 150})
        console.print(f"[bold]System prompt:[/bold]\n{prompt}\n")
        console.print(f"[bold]Tools:[/bold] {[t['name'] for t in TOOL_SCHEMAS]}")
        console.print(f"[bold]Dry run:[/bold] ~{est_in} prompt tokens (system + tools). Rough upper bound "
                      f"~${per_turn:.4f} per LLM call before caching; a 10-turn call with tools is "
                      f"roughly ${per_turn * 15:.2f} uncached, less with prompt caching.")
        return

    agent = CollectionsAgent(session, effort=args.effort)
    console.print(f"[bold]Call {session.call_id}[/bold] to {borrower['name']} ({args.borrower}, "
                  f"{borrower['dpd_bucket']} DPD, {borrower['preferred_language']})  "
                  f"[red]● recorded[/red]  model={agent.model} effort={args.effort}")
    console.print("[dim]You are the person answering the phone. /state = call state, /quit = hang up.[/dim]\n")

    text = console.input("[bold cyan]You (pick up the phone)> [/bold cyan]").strip() or "Hello?"
    while True:
        if text == "/quit":
            agent.abandon()
            break
        if text == "/state":
            console.print_json(json.dumps(session.snapshot(), default=str))
        else:
            with console.status("agent thinking..."):
                turn = agent.respond(text)
            show_tools(turn)
            if turn.warning:
                console.print(f"  [yellow]warning: {turn.warning}[/yellow]")
            console.print(f"[bold green]Agent>[/bold green] {turn.reply or '[dim](no reply)[/dim]'}")
            if turn.ended:
                break
        text = console.input("[bold cyan]You> [/bold cyan]").strip() or "..."

    lat = np.array(agent.llm_latencies) if agent.llm_latencies else np.array([0.0])
    u = agent.usage
    console.print(f"\n[bold]Call ended:[/bold] outcome={session.outcome}  turns={agent.turns}  "
                  f"LLM calls={len(agent.llm_latencies)}  latency p50={np.median(lat):.2f}s p95={np.quantile(lat, 0.95):.2f}s")
    console.print(f"[bold]Tokens:[/bold] {u['input_tokens']:,} in, {u['cache_read_input_tokens']:,} cache-read, "
                  f"{u['cache_creation_input_tokens']:,} cache-write, {u['output_tokens']:,} out.  "
                  f"[bold]Estimated cost:[/bold] ${agent.cost():.4f}")
    console.print(f"Transcript: {agent.transcript.path}")


if __name__ == "__main__":
    main()
