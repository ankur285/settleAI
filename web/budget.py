"""Spending caps for the public demo, stored in SQLite so they survive a restart of the app process.

Two limits, both per UTC day:
- a total USD budget across all visitors (Claude + speech), checked before every turn;
- a number of calls per visitor (visitor = hashed IP address).

This is the first line of defence. The second is the spend limit set in each provider's console,
because a host that wipes its disk on redeploy also wipes this file.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import config


def visitor_id(ip: str) -> str:
    """Store a hash, not the IP address."""
    return hashlib.sha256(f"settleai:{ip}".encode()).hexdigest()[:16]


class Budget:
    def __init__(self, path: Path = config.BUDGET_DB, daily_usd: float = config.DAILY_BUDGET_USD,
                 calls_per_visitor: int = config.CALLS_PER_VISITOR_PER_DAY, clock=None):
        self.daily_usd = daily_usd
        self.calls_per_visitor = calls_per_visitor
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS spend (day TEXT, call_id TEXT, kind TEXT, usd REAL, at TEXT);
            CREATE TABLE IF NOT EXISTS calls (day TEXT, visitor TEXT, call_id TEXT, at TEXT);
        """)

    def _day(self) -> str:
        return self._clock().strftime("%Y-%m-%d")

    def spent_today(self) -> float:
        with self._lock:
            row = self._db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend WHERE day = ?", (self._day(),)).fetchone()
        return float(row[0])

    def remaining(self) -> float:
        return max(0.0, self.daily_usd - self.spent_today())

    def can_spend(self, reserve_usd: float) -> bool:
        return self.remaining() >= reserve_usd

    def record(self, call_id: str, kind: str, usd: float) -> None:
        with self._lock:
            self._db.execute("INSERT INTO spend VALUES (?, ?, ?, ?, ?)",
                             (self._day(), call_id, kind, float(usd), self._clock().isoformat()))
            self._db.commit()

    def calls_today(self, visitor: str) -> int:
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) FROM calls WHERE day = ? AND visitor = ?",
                                   (self._day(), visitor)).fetchone()
        return int(row[0])

    def start_call(self, visitor: str, call_id: str, reserve_usd: float) -> str | None:
        """Register a call. Returns None if allowed, else the reason it's refused."""
        if not self.can_spend(reserve_usd):
            return "The demo's daily budget is used up. Please try again tomorrow."
        if self.calls_today(visitor) >= self.calls_per_visitor:
            return f"You've used your {self.calls_per_visitor} demo calls for today. Please try again tomorrow."
        with self._lock:
            self._db.execute("INSERT INTO calls VALUES (?, ?, ?, ?)",
                             (self._day(), visitor, call_id, self._clock().isoformat()))
            self._db.commit()
        return None
