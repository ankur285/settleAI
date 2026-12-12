"""Central config: model names, paths, seeds, pricing. No logic here."""
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- LLM models (override via .env) ---
AGENT_MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")
SIMULATOR_MODEL = os.getenv("SIMULATOR_MODEL", "claude-haiku-5-5")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", AGENT_MODEL)
LLM_BASELINE_MODEL = os.getenv("LLM_BASELINE_MODEL", AGENT_MODEL)

# USD per 1M tokens (input, output). Used only for cost estimates printed after runs.
MODEL_PRICING = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# USD per 1M tokens for prompt caching (cache read, 5-minute cache write).
CACHE_PRICING = {
    "claude-sonnet-5-5": (0.10, 2.50),
    "claude-sonnet-4-6": (0.30, 3.75),
    "claude-haiku-5-5": (0.01, 0.125),
}

# --- Agent ---
LENDER_NAME = "Chauhan Finance"  # fictional lender
AGENT_EFFORT = os.getenv("AGENT_EFFORT", "low")  # low = fastest replies (voice later); revisit with evals
AGENT_MAX_TOKENS = 8000
MAX_TOOL_STEPS_PER_TURN = 8   # API calls within one agent turn before we stop the loop
MAX_AGENT_TURNS = 30          # agent replies per call

# --- Paths ---
DATA_DIR = ROOT / "data"
PORTFOLIO_CSV = DATA_DIR / "portfolio.csv"
GROUND_TRUTH_CSV = DATA_DIR / "ground_truth.csv"
POLICY_DIR = ROOT / "policy"
LOGS_DIR = ROOT / "logs"
CACHE_DIR = ROOT / ".cache"

# --- Synthetic data ---
SEED = 42
N_BORROWERS = 500
DEFAULT_TIMEZONE = "Asia/Kolkata"
# Fixed "today" for the synthetic world, so the data is identical no matter when it's generated.
AS_OF = datetime(2026, 11, 27, 10, 0, tzinfo=ZoneInfo(DEFAULT_TIMEZONE))

# --- Evals (Weekend 3) ---
EVAL_MAX_TURNS = 14           # borrower turns per simulated call before the harness stops it
SIMULATOR_MAX_TOKENS = 400
JUDGE_MAX_TOKENS = 8000
JUDGE_EFFORT = os.getenv("JUDGE_EFFORT", "medium")
EVAL_RUNS_PER_PERSONA = 3

# --- Voice (Weekend 4): Sarvam AI speech-to-text and text-to-speech ---
SARVAM_BASE_URL = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai")
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
SARVAM_STT_MODE = os.getenv("SARVAM_STT_MODE", "codemix")  # Hindi words in Devanagari, English in English
# v4-flash at 16 kHz measured ~0.77 s per reply vs ~1.5 s for v3 at 22 kHz (12 Dec). Male voice, because the agent
# speaks Hindi in masculine forms ("bol raha hoon"); a female voice with masculine verbs sounds wrong.
SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")
SARVAM_TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh_enhi_banking")
SARVAM_TTS_SAMPLE_RATE = 16000
SARVAM_TIMEOUT_S = 20
# Prices checked 2026-12-12 on sarvam.ai/api-pricing (pay as you go). Used for cost estimates and the budget.
SARVAM_STT_INR_PER_MIN = 0.49
SARVAM_TTS_INR_PER_1K_CHARS = {"bulbul:v3": 3.00, "bulbul:v4-flash": 2.00}
USD_PER_INR = 1 / 88  # approximate exchange rate for cost estimates only

# --- Web demo: spending caps (override via env on the host) ---
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "2.00"))      # all visitors together, per UTC day
CALLS_PER_VISITOR_PER_DAY = int(os.getenv("CALLS_PER_VISITOR_PER_DAY", "3"))
MAX_CONCURRENT_CALLS = int(os.getenv("MAX_CONCURRENT_CALLS", "3"))
WEB_MAX_CALL_SECONDS = 300          # a call is cut off after 5 minutes
WEB_MAX_TURNS = 16                  # borrower turns per web call
WEB_MAX_AUDIO_SECONDS = 25          # per recording; Sarvam's REST speech-to-text accepts up to 30 s
WEB_MAX_AUDIO_BYTES = 1_500_000
WEB_MAX_TEXT_CHARS = 500
WEB_TURN_RESERVE_USD = 0.03         # budget a turn must have left before it starts (rough upper bound)
BUDGET_DB = Path(os.getenv("BUDGET_DB", str(ROOT / "logs" / "budget.sqlite3")))
