# SettleAI (portfolio MVP)

SettleAI is an AI collections agent for Indian lenders (banks / NBFCs). It decides **who to contact and when** (ML + deterministic compliance rules), **talks to the borrower** (LLM agent with tools), and is **measured** by an eval harness of simulated borrowers with hidden answer keys. It follows India's unified RBI loan-recovery rules (effective 1 Jan 2027).

**Why:** a portfolio project for AI PM roles in voice-AI / CX / BFSI. The goal is a working system plus an honest case study (see `DECISIONS.md`).

All data is synthetic. No real calls or messages are ever sent.

## Status
- [x] W1a: synthetic portfolio generator
- [x] W1b: compliance gate
- [x] W1c: propensity model
- [x] W1d: LLM ranking baseline
- [x] W2: text agent with tools (manual scenario testing in progress)
- [ ] W3: simulated borrowers + eval harness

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

# Tests
.\.venv\Scripts\python.exe -m pytest
```

## Environment variables
| Var | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | from W1d onward | Claude API access |
| `AGENT_MODEL`, `SIMULATOR_MODEL`, `JUDGE_MODEL` | no | Override model defaults in `config.py` |
