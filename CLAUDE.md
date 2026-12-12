# SettleAI — project instructions

Portfolio MVP: AI collections agent for Indian lenders (RBI unified recovery rules, effective 1 Jan 2027).
Weekends 1–3 were text/terminal only. Weekend 4b adds a voice web demo (`web/`, `voice/`) on top of the unchanged agent core.
Approved extra dependencies: matplotlib, pyyaml, fastapi, uvicorn, httpx.

## Hard guardrails
1. Synthetic data only. No real names, numbers, loan data, or PII.
2. No real outbound calls/messages. Every "send" is a mock that writes to `logs/`.
3. Compliance logic is deterministic Python, never an LLM.
4. The agent acts only through tools; it cannot invent offers outside `policy/repayment_policy.yaml`.

## Working rules
- Terminal-first: validate each stage with a CLI script before moving on.
- No Docker, auth, DBs, queues. CSV / JSON / SQLite at most.
- Model names live in `config.py` only. Never inline a model string.
- Every LLM-calling script: `--limit`, `--dry-run`, disk cache, estimated cost printed at the end.
- Thresholds/rules come from YAML in `policy/`, never hardcoded in logic.
- `ground_truth.csv` must never be read by scoring features or the agent (only by evals and model training labels).
- Log every meaningful decision in `DECISIONS.md` (date, decision, alternatives, why). Mark RBI rule interpretations.
- Ask before adding any dependency outside: anthropic, pandas, numpy, scikit-learn, faker, pydantic, pytest, rich, python-dotenv.
- Windows 11, PowerShell commands, `pathlib`, venv at `.venv`.
- Keep the agent core (`agent.py` + `tools.py`) transport-independent: text in, text out, tool calls.
