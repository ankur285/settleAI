"""Before/after chart of the W3 eval runs, for the README and case study.

Reads run CSVs from evals/reports/ (not in git, so run this where the reports exist) and writes
docs/eval_progress.png. Numbers are computed from the CSVs, never typed in.

Usage: python -m evals.make_charts [--out docs/eval_progress.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPORTS = Path(__file__).parent / "reports"
# (label, run id) in order. Final run's judge saw full tool results (2026-12-10).
RUNS = [("Baseline\n7 Dec", "20261207-150627"), ("Fix cycle 1\n7 Dec", "20261207-152840"),
        ("Fix cycle 2\n8 Dec", "20261208-150705"), ("W3 close\n10 Dec", "20261210-171905"),
        ("Settlement fix\n12 Dec", "20261212-173245")]
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def run_metrics(run_id: str) -> dict:
    path = REPORTS / f"{run_id}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Reports aren't in git; run this where the eval reports exist.")
    df = pd.read_csv(path)
    if df["error"].notna().any():
        raise SystemExit(f"{run_id} has errored calls; refusing to chart it.")
    n = len(df)
    return {"n": n, "violation_pct": 100 * (df["n_compliance_violations"] > 0).sum() / n,
            "outcome_pct": 100 * df["outcome_match"].sum() / n}


def panel(ax, labels, values, title):
    x = range(len(values))
    ax.bar(x, values, width=0.55, color=BLUE, zorder=2)
    for i, v in zip(x, values):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks(list(x), labels, fontsize=8.5, color=INK2)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=8.5, color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bfbfbf")
    ax.tick_params(length=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/eval_progress.png")
    args = ap.parse_args()

    metrics = [run_metrics(rid) for _, rid in RUNS]
    labels = [lbl for lbl, _ in RUNS]
    n_calls = {m["n"] for m in metrics}
    for (lbl, rid), m in zip(RUNS, metrics):
        print(f"{rid}: n={m['n']} violations={m['violation_pct']:.1f}% outcome={m['outcome_pct']:.1f}%")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    panel(a1, labels, [m["violation_pct"] for m in metrics], "Calls with ≥1 compliance violation (lower is better)")
    panel(a2, labels, [m["outcome_pct"] for m in metrics], "Calls ending in the expected outcome")
    fig.text(0.01, 0.01,
             f"SettleAI eval runs: 15 simulated borrowers x 3 runs = {'/'.join(map(str, sorted(n_calls)))} calls each. "
             "Violations include LLM-judge flags (some are false positives, read by hand).\n"
             "Fix cycle 1 also changed scoring (hang-ups). From 10 Dec the judge saw full tool results, "
             "so it is stricter than in earlier runs.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
