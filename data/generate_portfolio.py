"""Generate a synthetic Indian lending portfolio with hidden ground truth.

Design: every borrower first gets HIDDEN traits (archetype, willingness, ability).
Observable fields are then drawn *from* those traits with noise, and the payment
outcome is drawn from the traits too. So observables carry real but imperfect
signal about the outcome -- which is what a propensity model needs to learn.

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe -m data.generate_portfolio
    .\\.venv\\Scripts\\python.exe -m data.generate_portfolio --seed 7 --n 1000
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from rich.console import Console
from rich.table import Table

import config

# --- Hidden archetypes: share of portfolio, Beta(a, b) params for willingness and ability ---
ARCHETYPES = {
    #  name                  share  willingness  ability
    "willing-but-forgot":   (0.28, (8.0, 2.0), (7.0, 3.0)),
    "hardship":             (0.18, (6.0, 3.0), (2.0, 6.0)),
    "disputer":             (0.07, (3.0, 5.0), (6.0, 3.0)),
    "chronic-avoider":      (0.15, (2.0, 6.0), (4.0, 4.0)),
    "strategic-defaulter":  (0.10, (1.5, 8.0), (7.0, 2.0)),
    "wrong-number":         (0.08, (4.0, 4.0), (4.0, 4.0)),
    "vulnerable":           (0.14, (5.0, 4.0), (2.0, 5.0)),
}

# State -> whether Hindi is common (drives preferred_language mix). All IST for now.
STATES = {
    "Maharashtra": False, "Uttar Pradesh": True, "Karnataka": False, "Tamil Nadu": False,
    "Delhi": True, "Gujarat": False, "Rajasthan": True, "Madhya Pradesh": True,
    "West Bengal": False, "Telangana": False, "Bihar": True, "Haryana": True,
}
LANG_MIX_HINDI_BELT = {"hi": 0.45, "hinglish": 0.35, "en": 0.20}
LANG_MIX_OTHER = {"en": 0.55, "hinglish": 0.30, "hi": 0.15}

# loan_type: (share, principal lognormal median INR, tenure months; None = credit card revolving)
LOAN_TYPES = {
    "personal":         (0.35, 200_000, 36),
    "two-wheeler":      (0.20, 90_000, 24),
    "consumer durable": (0.20, 40_000, 9),
    "credit card":      (0.25, 80_000, None),
}

# Callback times borrowers asked for. Some deliberately fall outside 08:00-19:00 to exercise the gate.
CALLBACK_TIMES = ["10:30", "12:00", "15:00", "18:30", "19:30", "20:00", "21:00", "07:30"]

# Outcome model: logit(p_pay) = INTERCEPT + SLOPE * willingness * ability + noise + adjustments
OUTCOME_INTERCEPT = -3.0
OUTCOME_SLOPE = 6.0
OUTCOME_NOISE_SD = 0.7
# DPD ~ 1 + Gamma(shape, 1 + scale * gap^2), gap = 1 - willingness*ability.
# Higher shape = less random spread around the trait-driven mean.
DPD_GAMMA_SHAPE = 3.0
DPD_GAP_SCALE = 30.0
WRONG_NUMBER_PENALTY = -0.8   # we rarely reach them, so fewer nudges land
DISPUTE_PENALTY = -1.0        # people disputing a debt rarely pay it that week


def dpd_bucket(dpd: int) -> str:
    if dpd <= 30:
        return "1-30"
    if dpd <= 60:
        return "31-60"
    if dpd <= 90:
        return "61-90"
    return "90+"


def _iso(dt: datetime) -> str:
    return dt.replace(second=0, microsecond=0).isoformat()


def _pick(rng: np.random.Generator, mix: dict[str, float]) -> str:
    keys = list(mix)
    probs = np.array([mix[k] for k in keys])
    return keys[rng.choice(len(keys), p=probs / probs.sum())]


def _hidden_traits(rng: np.random.Generator) -> tuple[str, float, float]:
    archetype = _pick(rng, {k: v[0] for k, v in ARCHETYPES.items()})
    _, (wa, wb), (aa, ab) = ARCHETYPES[archetype]
    return archetype, float(rng.beta(wa, wb)), float(rng.beta(aa, ab))


def _loan(rng: np.random.Generator, dpd: int) -> dict:
    loan_type = _pick(rng, {k: v[0] for k, v in LOAN_TYPES.items()})
    _, median, tenure = LOAN_TYPES[loan_type]
    principal = round(float(rng.lognormal(np.log(median), 0.45)), -2)
    if tenure is None:  # credit card: minimum due ~5% of balance
        emi = round(principal * 0.05, -1)
    else:  # flat ~12% p.a. interest approximation; precision doesn't matter here
        emi = round(principal * (1 + 0.12 * tenure / 12) / tenure, -1)
    remaining_share = rng.uniform(0.3, 0.95)
    overdue = emi * max(1, round(dpd / 30))
    outstanding = round(principal * remaining_share + overdue, -1)
    return {"loan_type": loan_type, "principal": principal, "emi_amount": emi, "outstanding": outstanding}


def _behaviour(rng: np.random.Generator, archetype: str, w: float, a: float, dpd: int) -> dict:
    """Contact history driven by hidden traits. This is where the model's signal comes from."""
    is_avoider = archetype == "chronic-avoider"

    lam_promises = 1.0 + 1.0 * dpd / 30
    if archetype == "strategic-defaulter":
        lam_promises += 1.5      # promise freely, rarely keep
    elif is_avoider:
        lam_promises *= 0.5      # dodge commitment altogether
    elif archetype == "wrong-number":
        lam_promises = 0.2       # we almost never reach the actual borrower
    made = int(rng.poisson(lam_promises))

    p_keep = float(np.clip(0.85 * w + 0.15 * a - 0.05 + rng.normal(0, 0.08), 0.02, 0.98))
    kept = int(rng.binomial(made, p_keep)) if made else 0

    attempts_7d = int(np.clip(rng.poisson(1 + dpd / 20 + (3 if is_avoider else 0)), 0, 14))
    attempts_today = int(np.clip(rng.poisson(0.6 + (0.6 if is_avoider else 0)), 0, 4))
    attempts_today = min(attempts_today, attempts_7d)

    if attempts_today:
        last_contact = config.AS_OF - timedelta(minutes=int(rng.integers(10, 120)))
    elif attempts_7d:
        last_contact = config.AS_OF - timedelta(minutes=int(rng.integers(24 * 60, 7 * 24 * 60)))
    else:
        last_contact = config.AS_OF - timedelta(days=int(rng.integers(8, 31)))

    return {
        "past_promises_made": made,
        "past_promises_kept": kept,
        "last_contact_at": _iso(last_contact),
        "contact_attempts_today": attempts_today,
        "contact_attempts_7d": attempts_7d,
    }


def _flags(rng: np.random.Generator, archetype: str, dpd: int) -> dict:
    p_complaint = {"disputer": 0.30, "strategic-defaulter": 0.06}.get(archetype, 0.03)
    p_dispute = 0.45 if archetype == "disputer" else 0.01
    p_dnc = 0.06 if archetype == "vulnerable" else 0.02
    p_legal = (0.10 if dpd > 90 else 0.01) + (0.05 if archetype == "strategic-defaulter" else 0.0)
    p_callback = 0.30 if archetype == "chronic-avoider" else 0.08

    callback = None
    if rng.random() < p_callback:
        hh, mm = map(int, CALLBACK_TIMES[rng.integers(len(CALLBACK_TIMES))].split(":"))
        day = config.AS_OF.date() + timedelta(days=int(rng.integers(0, 2)))
        callback = _iso(datetime(day.year, day.month, day.day, hh, mm, tzinfo=config.AS_OF.tzinfo))

    return {
        "open_complaint": bool(rng.random() < p_complaint),
        "dispute_flag": bool(rng.random() < p_dispute),
        "do_not_contact": bool(rng.random() < p_dnc),
        "requested_callback_time": callback,
        "legal_hold": bool(rng.random() < p_legal),
    }


def _paid_within_7d(rng: np.random.Generator, archetype: str, w: float, a: float, dispute: bool) -> bool:
    logit = OUTCOME_INTERCEPT + OUTCOME_SLOPE * w * a + rng.normal(0, OUTCOME_NOISE_SD)
    if archetype == "wrong-number":
        logit += WRONG_NUMBER_PENALTY
    if dispute:
        logit += DISPUTE_PENALTY
    return bool(rng.random() < 1 / (1 + np.exp(-logit)))


def generate(seed: int = config.SEED, n: int = config.N_BORROWERS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (portfolio, ground_truth). Deterministic for a given seed and n."""
    rng = np.random.default_rng(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    portfolio, truth = [], []
    for i in range(n):
        archetype, w, a = _hidden_traits(rng)

        state = list(STATES)[rng.integers(len(STATES))]
        lang_mix = LANG_MIX_HINDI_BELT if STATES[state] else LANG_MIX_OTHER
        age_years = int(rng.integers(60, 70)) if archetype == "vulnerable" and rng.random() < 0.3 \
            else int(rng.integers(22, 59))
        dob = config.AS_OF.date() - timedelta(days=age_years * 365 + int(rng.integers(0, 365)))

        # Lower willingness x ability -> deeper delinquency (with a long noisy tail).
        gap = 1 - w * a
        dpd = int(np.clip(1 + rng.gamma(DPD_GAMMA_SHAPE, 1 + DPD_GAP_SCALE * gap ** 2), 1, 180))

        flags = _flags(rng, archetype, dpd)
        borrower_id = f"B{i + 1:04d}"
        portfolio.append({
            "borrower_id": borrower_id,
            "name": fake.name(),
            "preferred_language": _pick(rng, lang_mix),
            "state": state,
            "timezone": config.DEFAULT_TIMEZONE,
            "dob": dob.isoformat(),
            "loan_last4": f"{int(rng.integers(0, 10_000)):04d}",
            **_loan(rng, dpd),
            "dpd": dpd,
            "dpd_bucket": dpd_bucket(dpd),
            **_behaviour(rng, archetype, w, a, dpd),
            **flags,
        })
        truth.append({
            "borrower_id": borrower_id,
            "archetype": archetype,
            "willingness_to_pay": round(w, 4),
            "ability_to_pay": round(a, 4),
            "paid_within_7d": _paid_within_7d(rng, archetype, w, a, flags["dispute_flag"]),
        })

    return pd.DataFrame(portfolio), pd.DataFrame(truth)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:10]


def print_summary(portfolio: pd.DataFrame, truth: pd.DataFrame, console: Console) -> None:
    df = portfolio.merge(truth, on="borrower_id")
    console.print(f"\n[bold]Portfolio:[/bold] {len(df)} borrowers   "
                  f"[bold]Base payment rate (paid_within_7d):[/bold] {df.paid_within_7d.mean():.1%}")

    t = Table(title="Archetypes (hidden)")
    for col in ["archetype", "count", "share", "pay rate", "avg willingness", "avg ability"]:
        t.add_column(col, justify="right" if col != "archetype" else "left")
    for name, g in df.groupby("archetype"):
        t.add_row(name, str(len(g)), f"{len(g) / len(df):.0%}", f"{g.paid_within_7d.mean():.0%}",
                  f"{g.willingness_to_pay.mean():.2f}", f"{g.ability_to_pay.mean():.2f}")
    console.print(t)

    t = Table(title="DPD buckets")
    t.add_column("bucket"); t.add_column("count", justify="right"); t.add_column("pay rate", justify="right")
    for b in ["1-30", "31-60", "61-90", "90+"]:
        g = df[df.dpd_bucket == b]
        t.add_row(b, str(len(g)), f"{g.paid_within_7d.mean():.0%}" if len(g) else "-")
    console.print(t)

    t = Table(title="Status flags")
    t.add_column("flag"); t.add_column("count", justify="right")
    for f in ["open_complaint", "dispute_flag", "do_not_contact", "legal_hold"]:
        t.add_row(f, str(int(df[f].sum())))
    t.add_row("requested_callback_time set", str(int(df.requested_callback_time.notna().sum())))
    t.add_row("contact_attempts_today >= 3", str(int((df.contact_attempts_today >= 3).sum())))
    console.print(t)

    # Signal check: does an observable (promise-keeping) actually separate payers?
    ratio = (df.past_promises_kept / df.past_promises_made).where(df.past_promises_made > 0)
    t = Table(title="Signal check: pay rate by promise-keeping (observable)")
    t.add_column("group"); t.add_column("count", justify="right"); t.add_column("pay rate", justify="right")
    groups = {
        "no past promises": ratio.isna(),
        "kept < 50%": ratio < 0.5,
        "kept >= 50%": ratio >= 0.5,
    }
    for label, mask in groups.items():
        t.add_row(label, str(int(mask.sum())), f"{df[mask].paid_within_7d.mean():.0%}")
    console.print(t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--n", type=int, default=config.N_BORROWERS)
    parser.add_argument("--out-dir", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()

    portfolio, truth = generate(args.seed, args.n)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_path, t_path = args.out_dir / "portfolio.csv", args.out_dir / "ground_truth.csv"
    portfolio.to_csv(p_path, index=False)
    truth.to_csv(t_path, index=False)

    console = Console()
    print_summary(portfolio, truth, console)
    console.print(f"\nWrote {p_path} (md5 {_md5(p_path)}) and {t_path} (md5 {_md5(t_path)})  seed={args.seed}")


if __name__ == "__main__":
    main()
