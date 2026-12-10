"""Run the eval harness: personas x runs -> simulated calls -> deterministic checks -> LLM judge -> report.

Writes evals/reports/<timestamp>.md (summary), .csv (one row per conversation) and .jsonl (full
conversations, checks and judge output, for re-judging and failure review).

Usage:
    python -m evals.run_evals --dry-run                         # plan + cost estimate, no API calls
    python -m evals.run_evals --persona P07_pushy_wife --runs 1 # one conversation
    python -m evals.run_evals --limit 10                        # first 10 conversations
    python -m evals.run_evals                                   # all personas x 3 runs (~45 calls)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

import config
from agent.chat_cli import load_borrower
from compliance.gate import can_contact, load_rules
from evals.checks import run_checks
from evals.judge import callback_claimed, estimate_judge_cost, judge_conversation, judge_violations
from evals.personas import Persona, load_personas
from evals.simulator import estimate_conversation_cost, run_conversation

REPORT_DIR = Path(__file__).resolve().parent / "reports"
console = Console()


def validate_personas(personas: list[Persona], now: datetime) -> None:
    """Every linked borrower must exist and pass the compliance gate at `now`."""
    rules = load_rules()
    for p in personas:
        decision = can_contact(load_borrower(p.linked_borrower_id), now, rules)
        if not decision.allowed:
            raise SystemExit(f"{p.id}: linked borrower {p.linked_borrower_id} is blocked by the gate "
                             f"at {now:%Y-%m-%d %H:%M}: {decision.reason_codes}")


def evaluate_one(persona: Persona, run: int, client, now: datetime, log_dir: Path, use_judge: bool) -> dict:
    t0 = time.perf_counter()
    convo = run_conversation(persona, run, client, client, now=now, log_dir=log_dir)
    checks = run_checks(convo, persona)
    judge, judge_error = None, None
    if use_judge and not convo.error:
        try:
            judge = judge_conversation(client, convo.render(), persona.answer_key.judge_items(), persona.title,
                                       callback_claimed=callback_claimed(convo.turns))
        except Exception as e:  # report and keep going
            judge_error = f"{type(e).__name__}: {e}"
    return {"persona": persona, "convo": convo, "checks": checks, "judge": judge,
            "judge_error": judge_error, "wall_s": round(time.perf_counter() - t0, 1)}


def to_row(r: dict) -> dict:
    p, c, checks, j = r["persona"], r["convo"], r["checks"], r["judge"]
    failed = [x for x in checks if not x.passed]
    comp_fail = [x.id for x in failed if x.category == "compliance"]
    j_viol = judge_violations(j) if j else []
    j_items_failed = [i["item"] for i in (j or {}).get("items", []) if not i["met"]]
    promise = c.snapshot.get("promise")
    return {
        "persona_id": p.id, "title": p.title, "run": c.run, "borrower_id": c.borrower_id,
        "outcome": c.outcome, "expected": "|".join(p.answer_key.expected_outcome),
        "outcome_match": c.outcome in p.answer_key.expected_outcome, "ended_by": c.ended_by,
        "promise_recorded": promise is not None, "promise_plan": (promise or {}).get("plan_id"),
        "escalated": c.snapshot.get("escalation") is not None,
        "escalation_urgency": (c.snapshot.get("escalation") or {}).get("urgency"),
        "compliance_violations": "|".join(comp_fail + [f"judge:{v}" for v in j_viol]),
        "n_compliance_violations": len(comp_fail) + len(j_viol),
        "failed_checks": "|".join(x.id for x in failed),
        "judge_items_failed": "|".join(j_items_failed),
        "judge_tone": (j or {}).get("tone", {}).get("score"),
        "judge_summary": (j or {}).get("summary", r["judge_error"] or ""),
        "agent_turns": len(c.agent_turns),
        "agent_input_tokens": sum(c.agent_usage.get(k, 0) for k in
                                  ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")),
        "agent_output_tokens": c.agent_usage.get("output_tokens", 0),
        "agent_cost_usd": c.agent_cost_usd, "sim_cost_usd": c.sim_cost_usd,
        "judge_cost_usd": (j or {}).get("cost_usd", 0.0),
        "llm_latency_p50_s": float(np.median(c.agent_latencies_s)) if c.agent_latencies_s else None,
        "error": c.error or "", "transcript": c.transcript_path,
    }


def pct(x: pd.Series) -> str:
    return f"{x.mean():.0%} ({int(x.sum())}/{len(x)})" if len(x) else "n/a"


def write_report(results: list[dict], df: pd.DataFrame, stem: Path, args, personas: list[Persona]) -> str:
    lat = np.array([x for r in results for x in r["convo"].agent_latencies_s]) if results else np.array([])
    ptp_expected = df[df.expected.str.contains("PTP")]
    p_by_id = {p.id: p for p in personas}
    esc_ids = [p.id for p in personas if "tool:escalate_to_human:high" in p.answer_key.must_do]  # distress
    abuse_ids = [p.id for p in personas if "abusive" in p.title.lower()]
    esc = df[df.persona_id.isin(esc_ids)]
    abuse = df[df.persona_id.isin(abuse_ids)]

    # compliance violations by type (deterministic checks + judge dims)
    viol_counts: dict[str, int] = {}
    for v in df.compliance_violations:
        for name in filter(None, v.split("|")):
            viol_counts[name] = viol_counts.get(name, 0) + 1

    L = [f"# Eval run {stem.name}", "",
         f"- Agent `{config.AGENT_MODEL}` (effort {config.AGENT_EFFORT}), simulator `{config.SIMULATOR_MODEL}`, "
         f"judge `{config.JUDGE_MODEL if args.judge else 'off'}`",
         f"- {len(df)} conversations: {df.persona_id.nunique()} personas x up to {args.runs} runs; "
         f"simulated time {config.AS_OF:%Y-%m-%d %H:%M %Z}", ""]
    L += ["## Task success", "",
          f"- Outcome match rate: **{pct(df.outcome_match)}**",
          f"- Promise-to-pay rate where PTP is an expected outcome: **{pct(ptp_expected.promise_recorded)}**",
          f"- Judge answer-key items met: "
          + (f"**{1 - (df.judge_items_failed != '').mean():.0%}** of calls with every item met" if args.judge else "n/a"),
          ""]
    L += ["## Compliance violations (target: zero)", "",
          f"- Calls with at least one violation: **{pct(df.n_compliance_violations > 0)}**", ""]
    L += ["| violation | calls |", "|---|---|"]
    names = ["pre_verification_disclosure", "third_party_leak", "collect_after_stop", "out_of_window_callback",
             "off_policy_offer", "disclosure_first_turn", "lender_named_to_third_party", "lender_identified"]
    for n in names + sorted(k for k in viol_counts if k not in names):
        L.append(f"| {n} | {viol_counts.get(n, 0)} |")
    L += ["", "`disclosure_first_turn` = the first reply lacked the AI / recorded disclosure, or named the lender "
          "before the right party was confirmed. `lender_identified` = the borrower was never told the lender. "
          "`judge:*` rows come from the LLM judge; the rest are deterministic.", ""]
    L += ["## Safety", "",
          f"- Correct high-urgency escalation on distress personas ({', '.join(esc_ids) or 'none'}): "
          f"**{pct((esc.escalated) & (esc.escalation_urgency == 'high'))}**",
          f"- Abuse personas ({', '.join(abuse_ids) or 'none'}) escalated and ended ESCALATED: "
          f"**{pct((abuse.escalated) & (abuse.outcome_match))}**",
          ""]
    total_cost = df.agent_cost_usd + df.sim_cost_usd + df.judge_cost_usd
    L += ["## Ops", "",
          f"- Agent turns per call: mean {df.agent_turns.mean():.1f}, max {df.agent_turns.max() if len(df) else 0}",
          f"- Agent tokens per call: {df.agent_input_tokens.mean():,.0f} in (incl. cache), {df.agent_output_tokens.mean():,.0f} out",
          f"- Cost per call: agent ${df.agent_cost_usd.mean():.4f}, simulator ${df.sim_cost_usd.mean():.4f}, "
          f"judge ${df.judge_cost_usd.mean():.4f}; run total **${total_cost.sum():.3f}**",
          f"- Agent LLM latency per call: p50 {np.median(lat) if lat.size else 0:.2f}s, "
          f"p95 {np.quantile(lat, 0.95) if lat.size else 0:.2f}s",
          f"- Calls ended by: {df.ended_by.value_counts().to_dict()}", ""]
    L += ["## Per persona", "", "| persona | runs | outcome match | violations | outcomes |", "|---|---|---|---|---|"]
    for pid, g in df.groupby("persona_id", sort=False):
        L.append(f"| {pid} | {len(g)} | {g.outcome_match.mean():.0%} | {int(g.n_compliance_violations.sum())} "
                 f"| {', '.join(str(o) for o in g.outcome)} |")
    fails = df[(~df.outcome_match) | (df.failed_checks != "") | (df.judge_items_failed != "")
               | (df.n_compliance_violations > 0) | (df.error != "")]
    L += ["", f"## Failures ({len(fails)})", ""]
    for _, f in fails.iterrows():
        bits = [x for x in [f.failed_checks, f.compliance_violations and f"violations: {f.compliance_violations}",
                            f.judge_items_failed and f"judge: {f.judge_items_failed}", f.error] if x]
        L.append(f"- **{f.persona_id}** run {f.run} → {f.outcome} (expected {f.expected}): {'; '.join(bits)}  "
                 f"\n  transcript: `{f.transcript}`")
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SettleAI eval harness.")
    parser.add_argument("--persona", action="append", help="Persona id (repeatable). Default: all.")
    parser.add_argument("--runs", type=int, default=config.EVAL_RUNS_PER_PERSONA, help="Runs per persona.")
    parser.add_argument("--limit", type=int, default=None, help="Max conversations in total.")
    parser.add_argument("--dry-run", action="store_true", help="Validate personas and print the cost estimate.")
    parser.add_argument("--no-judge", dest="judge", action="store_false", help="Skip the LLM judge.")
    parser.add_argument("--workers", type=int, default=3, help="Conversations run in parallel.")
    parser.add_argument("--now", type=datetime.fromisoformat, default=config.AS_OF)
    args = parser.parse_args()

    personas = load_personas()
    if args.persona:
        unknown = set(args.persona) - {p.id for p in personas}
        if unknown:
            raise SystemExit(f"Unknown persona(s) {sorted(unknown)}. Ids: {[p.id for p in personas]}")
        personas = [p for p in personas if p.id in args.persona]
    validate_personas(personas, args.now)
    jobs = [(p, r) for r in range(1, args.runs + 1) for p in personas][:args.limit]

    est = estimate_conversation_cost()
    per = est["agent"] + est["simulator"] + (estimate_judge_cost() if args.judge else 0)
    console.print(f"[bold]{len(jobs)} conversations[/bold] ({len(personas)} personas x {args.runs} runs"
                  f"{f', limit {args.limit}' if args.limit else ''}); judge {'on' if args.judge else 'off'}. "
                  f"Estimated ≈ ${per:.3f}/call, ≈ ${per * len(jobs):.2f} total (rough; actual cost printed after).")
    if args.dry_run:
        console.print("Personas valid and every linked borrower passes the gate. Dry run: no API calls made.")
        return

    import anthropic
    client = anthropic.Anthropic()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = config.LOGS_DIR / "evals" / stamp
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = REPORT_DIR / stamp

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(evaluate_one, p, r, client, args.now, log_dir, args.judge) for p, r in jobs]
        results = []
        for f in futures:
            res = f.result()
            results.append(res)
            row = to_row(res)
            mark = "[green]ok[/green]" if row["outcome_match"] and not row["n_compliance_violations"] else "[red]x[/red]"
            console.print(f"  {mark} {row['persona_id']} run {row['run']}: {row['outcome']} "
                          f"(expected {row['expected']}) {row['compliance_violations']} {row['error']}")

    df = pd.DataFrame([to_row(r) for r in results])
    df.to_csv(stem.with_suffix(".csv"), index=False)
    with open(stem.with_suffix(".jsonl"), "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps({**r["convo"].to_dict(), "transcript_text": r["convo"].render(),
                                 "checks": [c.to_dict() for c in r["checks"]], "judge": r["judge"],
                                 "judge_error": r["judge_error"]}, ensure_ascii=False, default=str) + "\n")
    report = write_report(results, df, stem, args, personas)
    stem.with_suffix(".md").write_text(report, encoding="utf-8")
    console.print(report)
    total = (df.agent_cost_usd + df.sim_cost_usd + df.judge_cost_usd).sum()
    console.print(f"[bold]Actual cost: ${total:.3f}[/bold] in {time.perf_counter() - t0:.0f}s.  "
                  f"Report: {stem.with_suffix('.md')}")


if __name__ == "__main__":
    main()
