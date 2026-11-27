"""LLM baseline: ask Claude to score likelihood-to-pay for the same test borrowers
the ML model was evaluated on, then compare AUC, cost and latency.

Run scoring.propensity first (it writes scoring/reports/test_predictions.csv).

CLI (PowerShell):
    .\\.venv\\Scripts\\python.exe -m scoring.llm_baseline --dry-run
    .\\.venv\\Scripts\\python.exe -m scoring.llm_baseline --limit 5
    .\\.venv\\Scripts\\python.exe -m scoring.llm_baseline --limit 100
    .\\.venv\\Scripts\\python.exe -m scoring.llm_baseline --limit 100 --consistency 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import config
from scoring.propensity import LABEL, REPORT_DIR, build_features, load_labelled, make_models

CACHE_DIR = config.CACHE_DIR / "llm_baseline"
TEST_PREDICTIONS = REPORT_DIR / "test_predictions.csv"
MAX_TOKENS = 4000          # room for adaptive thinking + a short JSON answer
MAX_WORKERS = 5
EST_OUTPUT_TOKENS = 120    # dry-run assumption; measured ~92/call at effort=low (2026-11-28)

SYSTEM_PROMPT = """You are an experienced collections analyst at an Indian NBFC.
Given one delinquent borrower's account data, estimate the probability (0 to 1) that they pay
their overdue amount within the next 7 days. Use only the data provided.
Return a calibrated probability, not a label, and a one-sentence reason."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "probability": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["probability", "reason"],
    "additionalProperties": False,
}


# ---------- Prompt ----------

def borrower_text(row: pd.Series, base_rate: float) -> str:
    """Same observable fields the ML model sees (no name, age, state or language)."""
    callback = row.requested_callback_time if isinstance(row.requested_callback_time, str) else "none"
    return f"""Today is {config.AS_OF:%Y-%m-%d %H:%M} IST. Across this portfolio, about {base_rate:.0%} of borrowers pay within 7 days.

Borrower account:
- Loan type: {row.loan_type}
- Principal: INR {row.principal:,.0f}; EMI / minimum due: INR {row.emi_amount:,.0f}; outstanding: INR {row.outstanding:,.0f}
- Days past due: {row.dpd} (bucket {row.dpd_bucket})
- Past promises to pay: {row.past_promises_made} made, {row.past_promises_kept} kept
- Last contact attempt: {row.last_contact_at}
- Contact attempts: {row.contact_attempts_today} today, {row.contact_attempts_7d} in the last 7 days
- Open complaint: {row.open_complaint}; dispute raised: {row.dispute_flag}; legal hold: {row.legal_hold}; do-not-contact: {row.do_not_contact}
- Requested callback time: {callback}

Estimate the probability this borrower pays within 7 days."""


# ---------- LLM call with disk cache ----------

def _cache_key(model: str, effort: str, prompt: str) -> str:
    return hashlib.sha256(json.dumps([model, effort, SYSTEM_PROMPT, prompt]).encode()).hexdigest()[:24]


def score_one(client: anthropic.Anthropic, model: str, effort: str, prompt: str, use_cache: bool = True) -> dict:
    path = CACHE_DIR / f"{_cache_key(model, effort, prompt)}.json"
    if use_cache and path.exists():
        return {**json.loads(path.read_text()), "cached": True}

    t0 = time.perf_counter()
    response = client.beta.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the model refuses, the API retries on a fallback model in the same call
    )
    latency = time.perf_counter() - t0

    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"stop_reason={response.stop_reason} (request {response._request_id})")
    text = next(b.text for b in response.content if b.type == "text")
    parsed = json.loads(text)
    result = {
        "probability": float(np.clip(parsed["probability"], 0.0, 1.0)),
        "reason": parsed["reason"],
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "latency_s": round(latency, 3),
        "served_by": response.model,
    }
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
    return {**result, "cached": False}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in config.MODEL_PRICING:
        raise KeyError(f"No pricing for {model} in config.MODEL_PRICING")
    p_in, p_out = config.MODEL_PRICING[model]
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


# ---------- Main ----------

def load_test_set(limit: int) -> tuple[pd.DataFrame, float]:
    if not TEST_PREDICTIONS.exists():
        raise SystemExit(f"{TEST_PREDICTIONS} not found. Run: .\\.venv\\Scripts\\python.exe -m scoring.propensity")
    preds = pd.read_csv(TEST_PREDICTIONS).head(limit)
    portfolio, y = load_labelled()
    train_mask = ~portfolio.borrower_id.isin(pd.read_csv(TEST_PREDICTIONS).borrower_id)
    base_rate = float(y[train_mask].mean())  # from TRAINING rows only, as the ML model would know it
    return preds.merge(portfolio, on="borrower_id", validate="one_to_one"), base_rate


def ml_latency_per_borrower(test: pd.DataFrame) -> float:
    """Time logistic regression inference for the same borrowers (seconds per borrower)."""
    portfolio, y = load_labelled()
    train = ~portfolio.borrower_id.isin(test.borrower_id)
    model = make_models()["logistic_regression"].fit(build_features(portfolio[train]), y[train])
    X = build_features(test[portfolio.columns])
    t0 = time.perf_counter()
    for _ in range(20):
        model.predict_proba(X)
    return (time.perf_counter() - t0) / 20 / len(X)


def run_consistency(client, model, effort, prompts: list[str], console: Console) -> dict:
    """Re-score the same borrowers twice more with the cache off: how much do scores move?"""
    console.print(f"Consistency check: re-scoring {len(prompts)} borrowers x2 (cache bypassed)...")
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        reruns = [list(pool.map(lambda p: score_one(client, model, effort, p, use_cache=False), prompts))
                  for _ in range(2)]
    first = [score_one(client, model, effort, p) for p in prompts]  # cached originals
    probs = np.array([[r["probability"] for r in run] for run in [first, *reruns]])  # 3 x N
    spread = probs.max(axis=0) - probs.min(axis=0)
    calls = [r for run in reruns for r in run]
    return {
        "n": len(prompts),
        "mean_max_minus_min": round(float(spread.mean()), 3),
        "worst_max_minus_min": round(float(spread.max()), 3),
        "extra_cost_usd": round(sum(cost_usd(model, r["input_tokens"], r["output_tokens"]) for r in calls), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM likelihood-to-pay baseline vs the ML model.")
    parser.add_argument("--limit", type=int, default=100, help="Number of test borrowers to score.")
    parser.add_argument("--dry-run", action="store_true", help="Show a prompt and cost estimate; no API calls.")
    parser.add_argument("--model", default=config.LLM_BASELINE_MODEL)
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--consistency", type=int, default=0, metavar="N",
                        help="Also re-score N borrowers twice with the cache off, to measure score variance.")
    args = parser.parse_args()
    console = Console()

    test, base_rate = load_test_set(args.limit)
    prompts = [borrower_text(row, base_rate) for _, row in test.iterrows()]

    if args.dry_run:
        est_in = int(len(SYSTEM_PROMPT + prompts[0]) / 3.5) + 300  # rough chars->tokens + schema overhead
        est = cost_usd(args.model, est_in * len(prompts), EST_OUTPUT_TOKENS * len(prompts))
        console.print(f"[bold]System prompt:[/bold]\n{SYSTEM_PROMPT}\n\n[bold]Example user prompt:[/bold]\n{prompts[0]}\n")
        console.print(f"[bold]Dry run:[/bold] {len(prompts)} calls to {args.model} (effort={args.effort}). "
                      f"Estimated ~{est_in} in / ~{EST_OUTPUT_TOKENS} out tokens per call -> ~${est:.3f} "
                      f"(+ ~${est * 2 * args.consistency / max(len(prompts), 1):.3f} for --consistency). Cached calls are free.")
        return

    client = anthropic.Anthropic()
    console.print(f"Scoring {len(prompts)} borrowers with {args.model} (effort={args.effort})...")

    def safe_score(prompt: str) -> dict:
        try:
            return score_one(client, args.model, args.effort, prompt)
        except anthropic.AuthenticationError:
            raise SystemExit("Authentication failed: check ANTHROPIC_API_KEY in .env")
        except (anthropic.APIStatusError, anthropic.APIConnectionError, RuntimeError, json.JSONDecodeError) as e:
            return {"error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        results = list(pool.map(safe_score, prompts))

    out = test[["borrower_id", LABEL, "logistic_regression_score", "gradient_boosting_score"]].copy()
    res = pd.DataFrame(results)
    for col in ["probability", "reason", "input_tokens", "output_tokens", "latency_s", "cached", "error"]:
        out[col if col != "probability" else "llm_score"] = res[col] if col in res else None
    errors = out[out.error.notna()]
    ok = out[out.error.isna()].copy()
    if errors.size:
        console.print(f"[red]{len(errors)} calls failed[/red]: {errors.error.iloc[0]}")
    if len(ok) < 2 or ok[LABEL].nunique() < 2:
        raise SystemExit("Not enough successful results to compute AUC.")

    # --- Metrics on the same borrowers ---
    y = ok[LABEL].astype(int)
    tokens_in, tokens_out = int(ok.input_tokens.sum()), int(ok.output_tokens.sum())
    run_cost = cost_usd(args.model, tokens_in, tokens_out)
    per_1k = run_cost / len(ok) * 1000
    lat = ok.latency_s.astype(float)
    ml_lat = ml_latency_per_borrower(test)
    rho = spearmanr(ok.llm_score, ok.logistic_regression_score).statistic

    metrics = {
        "n": len(ok), "model": args.model, "effort": args.effort, "failed_calls": len(errors),
        "auc": {
            "llm": round(roc_auc_score(y, ok.llm_score), 3),
            "logistic_regression": round(roc_auc_score(y, ok.logistic_regression_score), 3),
            "gradient_boosting": round(roc_auc_score(y, ok.gradient_boosting_score), 3),
        },
        "llm_distinct_scores": int(ok.llm_score.nunique()),
        "spearman_llm_vs_lr": round(float(rho), 3),
        "tokens": {"input": tokens_in, "output": tokens_out,
                   "avg_in": round(tokens_in / len(ok)), "avg_out": round(tokens_out / len(ok))},
        "cost_usd": {"this_run_equiv": round(run_cost, 4), "per_1000_borrowers": round(per_1k, 2)},
        "latency_s": {"llm_p50": round(float(lat.median()), 2), "llm_p95": round(float(lat.quantile(0.95)), 2),
                      "ml_per_borrower": float(f"{ml_lat:.2e}")},
    }
    if args.consistency:
        metrics["consistency"] = run_consistency(client, args.model, args.effort, prompts[:args.consistency], console)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORT_DIR / "llm_baseline.csv", index=False)
    (REPORT_DIR / "llm_baseline_metrics.json").write_text(json.dumps(metrics, indent=2))

    t = Table(title=f"ML vs LLM on the same {len(ok)} test borrowers (base rate {y.mean():.0%})")
    for col in ["approach", "AUC", "cost / 1,000 borrowers", "latency per borrower"]:
        t.add_column(col, justify="left" if col == "approach" else "right")
    t.add_row("Logistic regression", f"{metrics['auc']['logistic_regression']:.3f}", "≈ $0.00", f"{ml_lat * 1e3:.3f} ms")
    t.add_row("Gradient boosting", f"{metrics['auc']['gradient_boosting']:.3f}", "≈ $0.00", "(similar)")
    t.add_row(f"LLM ({args.model}, {args.effort})", f"{metrics['auc']['llm']:.3f}", f"${per_1k:.2f}",
              f"p50 {metrics['latency_s']['llm_p50']}s / p95 {metrics['latency_s']['llm_p95']}s")
    console.print(t)
    console.print(f"LLM used {metrics['llm_distinct_scores']} distinct score values; "
                  f"rank correlation with LR = {metrics['spearman_llm_vs_lr']}")
    if "consistency" in metrics:
        c = metrics["consistency"]
        console.print(f"Consistency over 3 runs of {c['n']} borrowers: mean score swing {c['mean_max_minus_min']}, "
                      f"worst {c['worst_max_minus_min']}")
    n_cached = int(ok.cached.sum())
    fresh = ok[~ok.cached.astype(bool)]
    spent = cost_usd(args.model, int(fresh.input_tokens.sum()), int(fresh.output_tokens.sum()))
    spent += metrics.get("consistency", {}).get("extra_cost_usd", 0.0)
    console.print(f"\n[bold]Tokens:[/bold] {tokens_in:,} in / {tokens_out:,} out "
                  f"(avg {metrics['tokens']['avg_in']} / {metrics['tokens']['avg_out']} per call).")
    console.print(f"[bold]Estimated cost:[/bold] ${spent:.4f} actually spent this run "
                  f"({n_cached} of {len(ok)} served from cache); full uncached cost ${run_cost:.4f}.")
    console.print(f"Wrote {REPORT_DIR / 'llm_baseline.csv'} and llm_baseline_metrics.json")


if __name__ == "__main__":
    main()
