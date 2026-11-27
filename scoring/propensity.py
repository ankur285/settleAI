"""Propensity-to-pay model: who is most likely to pay within 7 days?

Trains logistic regression (baseline) and gradient boosting on OBSERVABLE fields
only, reports AUC / calibration / top features / top-decile precision, then
produces today's ranked call list filtered through the compliance gate.

CLI (PowerShell):
    .\\.venv\\Scripts\\python.exe -m scoring.propensity
    .\\.venv\\Scripts\\python.exe -m scoring.propensity --now 2026-11-27T15:00:00+05:30
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from compliance.gate import evaluate_portfolio, load_rules

REPORT_DIR = config.ROOT / "scoring" / "reports"
CALL_LIST_CSV = config.DATA_DIR / "call_list_today.csv"
TEST_FRACTION = 0.3
TOP_FRACTION = 0.10
CV_FOLDS = 5
CALIBRATION_BINS = 5  # small test set (~150 rows): more bins would be mostly noise

LABEL = "paid_within_7d"
HIDDEN = {"archetype", "willingness_to_pay", "ability_to_pay", LABEL}

NUMERIC_FEATURES = [
    "principal", "emi_amount", "outstanding", "outstanding_to_emi", "dpd",
    "past_promises_made", "past_promises_kept", "promise_keep_rate", "has_promise_history",
    "days_since_last_contact", "contact_attempts_today", "contact_attempts_7d",
    "open_complaint", "dispute_flag", "do_not_contact", "legal_hold", "has_callback_request",
]
CATEGORICAL_FEATURES = ["loan_type"]
# Deliberately NOT used: name, dob/age, state, preferred_language, loan_last4 (see DECISIONS.md).


# ---------- Data & features ----------

def load_labelled(portfolio_csv: Path = config.PORTFOLIO_CSV,
                  truth_csv: Path = config.GROUND_TRUTH_CSV) -> tuple[pd.DataFrame, pd.Series]:
    for p in (portfolio_csv, truth_csv):
        if not p.exists():
            raise SystemExit(f"{p} not found. Run: .\\.venv\\Scripts\\python.exe -m data.generate_portfolio")
    portfolio = pd.read_csv(portfolio_csv)
    labels = pd.read_csv(truth_csv, usecols=["borrower_id", LABEL])  # only the label, never the traits
    df = portfolio.merge(labels, on="borrower_id", validate="one_to_one")
    return df.drop(columns=[LABEL]), df[LABEL].astype(int)


def build_features(portfolio: pd.DataFrame, as_of: datetime = config.AS_OF) -> pd.DataFrame:
    """Observable-only feature matrix, indexed by borrower_id."""
    leaked = HIDDEN & set(portfolio.columns)
    if leaked:
        raise ValueError(f"Hidden ground-truth columns in features: {sorted(leaked)}")

    p = portfolio.set_index("borrower_id")
    made = p.past_promises_made
    last_contact = pd.to_datetime(p.last_contact_at, utc=True)

    X = pd.DataFrame(index=p.index)
    for col in ["principal", "emi_amount", "outstanding", "dpd", "past_promises_made",
                "past_promises_kept", "contact_attempts_today", "contact_attempts_7d"]:
        X[col] = p[col].astype(float)
    X["outstanding_to_emi"] = p.outstanding / p.emi_amount
    # No history -> rate is undefined. Use 0 plus an indicator so the model can tell "0 of 0" from "0 of 3".
    X["promise_keep_rate"] = (p.past_promises_kept / made).where(made > 0, 0.0)
    X["has_promise_history"] = (made > 0).astype(float)
    X["days_since_last_contact"] = (pd.Timestamp(as_of).tz_convert("UTC") - last_contact).dt.total_seconds() / 86400
    for flag in ["open_complaint", "dispute_flag", "do_not_contact", "legal_hold"]:
        X[flag] = p[flag].astype(float)
    X["has_callback_request"] = p.requested_callback_time.notna().astype(float)
    X["loan_type"] = p.loan_type
    return X[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_models(seed: int = config.SEED) -> dict[str, Pipeline]:
    def prep() -> ColumnTransformer:
        return ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ])

    return {
        "logistic_regression": Pipeline([("prep", prep()), ("clf", LogisticRegression(max_iter=1000))]),
        # Shallow trees + subsampling: with ~350 training rows, deeper trees just memorise noise.
        "gradient_boosting": Pipeline([("prep", prep()), ("clf", GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed))]),
    }


# ---------- Metrics ----------

def top_fraction_precision(y_true: np.ndarray, scores: np.ndarray, frac: float = TOP_FRACTION) -> float:
    """Of the top `frac` highest-scored borrowers, what share actually paid?"""
    k = max(1, int(round(len(scores) * frac)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(np.asarray(y_true)[top].mean())


def feature_names(model: Pipeline) -> list[str]:
    return [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]


def top_features(name: str, model: Pipeline, n: int = 8) -> list[tuple[str, float]]:
    clf = model.named_steps["clf"]
    weights = clf.coef_[0] if name == "logistic_regression" else clf.feature_importances_
    pairs = sorted(zip(feature_names(model), weights), key=lambda t: -abs(t[1]))
    return [(f, float(w)) for f, w in pairs[:n]]


# ---------- Report pieces ----------

def save_calibration(y_test: pd.Series, probs: dict[str, np.ndarray], out_dir: Path) -> pd.DataFrame:
    rows = []
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfectly calibrated")
    for name, p in probs.items():
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=CALIBRATION_BINS, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
        rows += [{"model": name, "bin": i + 1, "mean_predicted": round(mp, 3), "actual_pay_rate": round(fp, 3)}
                 for i, (mp, fp) in enumerate(zip(mean_pred, frac_pos))]
    ax.set_xlabel("Predicted probability of paying"); ax.set_ylabel("Actual pay rate")
    ax.set_title("Calibration (test set, quantile bins)"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out_dir / "calibration.png", dpi=120); plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "calibration.csv", index=False)
    return table


def build_call_list(model: Pipeline, portfolio: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Score everyone, keep only borrowers the compliance gate allows right now, rank by score."""
    gated = evaluate_portfolio(portfolio, now, load_rules())
    scores = model.predict_proba(build_features(portfolio))[:, 1]
    gated["propensity"] = np.round(scores, 4)
    allowed = gated[gated.allowed].sort_values("propensity", ascending=False).reset_index(drop=True)
    allowed.insert(0, "rank", allowed.index + 1)
    return allowed[["rank", "borrower_id", "propensity", "dpd", "dpd_bucket", "outstanding",
                    "loan_type", "preferred_language", "contact_attempts_today"]]


# ---------- Main ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train propensity models and build today's call list.")
    parser.add_argument("--now", type=datetime.fromisoformat, default=config.AS_OF,
                        help="Time for the compliance gate (ISO with offset). Default: AS_OF.")
    args = parser.parse_args()

    console = Console()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    portfolio, y = load_labelled()
    X = build_features(portfolio)
    y.index = X.index

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_FRACTION, stratify=y, random_state=config.SEED)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=config.SEED)

    models, probs, metrics = make_models(), {}, {}
    for name, model in models.items():
        cv_auc = cross_val_score(make_models()[name], X, y, cv=cv, scoring="roc_auc")
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        probs[name] = p
        metrics[name] = {
            "test_auc": round(roc_auc_score(y_te, p), 3),
            "cv_auc_mean": round(cv_auc.mean(), 3),
            "cv_auc_sd": round(cv_auc.std(), 3),
            "brier": round(brier_score_loss(y_te, p), 3),
            "top_decile_precision": round(top_fraction_precision(y_te.values, p), 3),
        }

    base_rate = float(y_te.mean())
    t = Table(title=f"Model comparison (test n={len(y_te)}, base pay rate {base_rate:.0%})")
    for col in ["model", "test AUC", f"CV AUC ({CV_FOLDS}-fold)", "Brier", "top-10% precision", "lift"]:
        t.add_column(col, justify="left" if col == "model" else "right")
    for name, m in metrics.items():
        t.add_row(name, f"{m['test_auc']:.3f}", f"{m['cv_auc_mean']:.3f} ± {m['cv_auc_sd']:.3f}",
                  f"{m['brier']:.3f}", f"{m['top_decile_precision']:.0%}",
                  f"{m['top_decile_precision'] / base_rate:.1f}x")
    console.print(t)

    for name, model in models.items():
        ft = Table(title=f"Top features: {name}" + (" (standardised coefficient)" if name == "logistic_regression"
                                                    else " (importance)"))
        ft.add_column("feature"); ft.add_column("weight", justify="right")
        for f, w in top_features(name, model):
            ft.add_row(f, f"{w:+.3f}" if name == "logistic_regression" else f"{w:.3f}")
        console.print(ft)

    cal = save_calibration(y_te, probs, REPORT_DIR)
    ct = Table(title="Calibration (test set)")
    for col in ["model", "bin", "mean predicted", "actual pay rate"]:
        ct.add_column(col, justify="right" if col != "model" else "left")
    for r in cal.itertuples():
        ct.add_row(r.model, str(r.bin), f"{r.mean_predicted:.2f}", f"{r.actual_pay_rate:.2f}")
    console.print(ct)

    # Pick by cross-validated AUC: steadier than one 150-row test split.
    best = max(metrics, key=lambda n: metrics[n]["cv_auc_mean"])
    pd.DataFrame({"borrower_id": X_te.index, LABEL: y_te.values,
                  **{f"{n}_score": np.round(p, 4) for n, p in probs.items()}}
                 ).to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(
        {"base_rate_test": round(base_rate, 3), "selected_model": best, "models": metrics}, indent=2))

    # Final model: refit the selected one on all labelled data, then rank today's gated book.
    final = make_models()[best].fit(X, y)
    call_list = build_call_list(final, portfolio, args.now)
    call_list.to_csv(CALL_LIST_CSV, index=False)

    lt = Table(title=f"Today's call list: top 10 of {len(call_list)} contactable (model: {best}, now={args.now:%Y-%m-%d %H:%M %Z})")
    for col in ["rank", "borrower_id", "propensity", "dpd_bucket", "outstanding", "loan_type"]:
        lt.add_column(col, justify="right" if col in {"rank", "propensity", "outstanding"} else "left")
    for r in call_list.head(10).itertuples():
        lt.add_row(str(r.rank), r.borrower_id, f"{r.propensity:.2f}", r.dpd_bucket, f"₹{r.outstanding:,.0f}", r.loan_type)
    console.print(lt)
    console.print(f"\nWrote {REPORT_DIR / 'metrics.json'}, calibration.png/.csv, test_predictions.csv and {CALL_LIST_CSV}")


if __name__ == "__main__":
    main()
