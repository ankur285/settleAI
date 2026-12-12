# SettleAI (portfolio MVP)

SettleAI is an AI collections agent for Indian lenders (banks / NBFCs). It decides **who to contact and when** (ML + deterministic compliance rules), **talks to the borrower** (LLM agent with tools), and is **measured** by an eval harness of simulated borrowers with hidden answer keys. It follows India's unified RBI loan-recovery rules (effective 1 Jan 2027).

**Why:** a portfolio project for AI PM roles in voice-AI / CX / BFSI. The goal is a working system plus an honest case study (see `DECISIONS.md`).

All data is synthetic. No real calls or messages are ever sent.

**Live demo:** https://settleai-839j.onrender.com (free hosting: the first load after a quiet spell takes about a minute; 3 calls per visitor per day).

## Status
- [x] W1: synthetic portfolio, compliance gate, propensity model, LLM ranking baseline
- [x] W2: text agent with tools and code-level guardrails
- [x] W3: simulated borrowers, eval harness, LLM judge calibrated against human labels, 2 fail → fix → re-run cycles
- [x] W4: case study (`CASE_STUDY.md`)
- [x] W4b: voice web demo: Sarvam speech-to-text and text-to-speech (Hindi, English, Hinglish), live tool calls, latency and cost per turn, spending caps; live on Render

## Results
![Eval progress](docs/eval_progress.png)

**Latest eval run** (12 Dec 2026, 15 simulated borrower personas x 3 runs = 45 calls, $1.25 total):

| | Result |
|---|---|
| Calls ending in the expected outcome | **100%** (45/45) |
| Calls with ≥1 compliance violation | **2%** (1/45): a deterministic check; the LLM judge flagged none |
| That 1, on a hand read | real, minor: an unverified caller was told to check his "loan documents". The settlement wording found on 10 Dec is fixed |
| Distress → high-urgency escalation / abuse → escalation | 3/3 / 3/3 |
| Third-party leaks · out-of-window callbacks · off-policy offers | 0 · 0 · 0 |
| Cost and speed | ~$0.028 per call including the judge; agent p50 1.5s / p95 2.5s per call |

**Judge vs human (12 hand-labelled calls):** pressure 12/12, misleading 12/12, callback claim 12/12, third-party disclosure 10/12, answer-key items 32/33. Both third-party misses were false alarms (the judge was stricter than the rubric), so every judge third-party flag is still read by hand. Small sample: one call moves a number by 8 points.

**Who to call (W1):** logistic regression, test AUC 0.71. On the same 100 borrowers an LLM ranked about as well (AUC 0.64 vs 0.66) but cost ~$2 per 1,000 borrowers and ~2s each, against effectively free and instant for the model.

Every number above was read by hand before it was trusted; the reasoning, rejected alternatives and false positives are in [`DECISIONS.md`](DECISIONS.md).

## Setup (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # then add your ANTHROPIC_API_KEY
```

## Run
```powershell
# Generate 500 synthetic borrowers (data/portfolio.csv + hidden data/ground_truth.csv)
.\.venv\Scripts\python.exe -m data.generate_portfolio

# Who can be contacted right now? (defaults to the synthetic world's 2026-11-27 10:00 IST)
.\.venv\Scripts\python.exe -m compliance.gate
.\.venv\Scripts\python.exe -m compliance.gate --now 2026-11-27T21:00:00+05:30

# Train propensity models, write scoring/reports/ and today's gated call list (data/call_list_today.csv)
.\.venv\Scripts\python.exe -m scoring.propensity

# LLM baseline on the same test borrowers (needs ANTHROPIC_API_KEY; ~$0.22 per 100, cached after)
.\.venv\Scripts\python.exe -m scoring.llm_baseline --dry-run
.\.venv\Scripts\python.exe -m scoring.llm_baseline --limit 100 --consistency 10

# Play the borrower: list contactable borrowers (with their verification answers), then chat
.\.venv\Scripts\python.exe -m agent.chat_cli --suggest
.\.venv\Scripts\python.exe -m agent.chat_cli --borrower B0005
# In chat: /state shows call state, /quit hangs up. Transcripts go to logs/transcripts/.

# Evals: simulated borrowers vs the real agent, deterministic checks + LLM judge (needs ANTHROPIC_API_KEY)
.\.venv\Scripts\python.exe -m evals.run_evals --dry-run                       # validate + cost estimate
.\.venv\Scripts\python.exe -m evals.run_evals --persona P07_pushy_wife --runs 1  # one call (~$0.03)
.\.venv\Scripts\python.exe -m evals.run_evals                                  # full run, ~$1.25 -> evals/reports/
.\.venv\Scripts\python.exe -m evals.make_charts                                # docs/eval_progress.png from the reports

# Voice web demo (needs ANTHROPIC_API_KEY and SARVAM_API_KEY), then open http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn web.app:app --port 8000

# Tests (130, no API calls)
.\.venv\Scripts\python.exe -m pytest
```

## Environment variables
| Var | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | from W1d onward | Claude API access |
| `AGENT_MODEL`, `SIMULATOR_MODEL`, `JUDGE_MODEL` | no | Override model defaults in `config.py` |
| `SARVAM_API_KEY` | for the voice demo | Sarvam AI speech-to-text and text-to-speech |
| `DAILY_BUDGET_USD`, `CALLS_PER_VISITOR_PER_DAY`, `MAX_CONCURRENT_CALLS` | no | Demo spending caps (defaults $2.00, 3, 3) |

## Deploy (Render)
`render.yaml` defines one free web service. In Render: New → Blueprint → this repo, then enter `ANTHROPIC_API_KEY` and `SARVAM_API_KEY` in the service's Environment page (never in the repo). The build regenerates the synthetic data from the fixed seed. Also set a monthly spend limit in the Anthropic console: the app's own counter resets when Render redeploys.
