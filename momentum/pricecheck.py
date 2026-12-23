"""
Is the session a book is about to be built from actually there?

WHY IT EXISTS

On 2026-12-22, almost six hours after the close, Yahoo had posted volumes but
no closing prices for all but 3 of 749 pool names.  The loaders drop a session
only when EVERY name is blank, so three posted names let it through: Track J
printed an empty sleeve, overwrote the live book with it and exited 0.

This runs on the prices as they arrive, before anything is ranked or written.

THE LIMITS come from the pool's own history, 2010 to 2026-12-21:

    coverage    share of recently-priced names with a close on the session.
                Never below 99.8% on a real session; 0.4% on 2026-12-22.
                Refused below 98%.
    repeated    share of names whose close equals the previous close exactly,
                which is what a provider re-serving yesterday looks like.
                Never above 4.7%.  Refused above 10%.
    SPY         no new close (the loaders forward-fill SPY, which hides it).
                A genuine unchanged close happens about once a year.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from .data import MARKET_CLOSE_ET, _et_now, expected_last_session

MIN_COVERAGE = 0.98
MAX_REPEATED = 0.10
BIG_MOVE = 0.50
RECENT = 5                # sessions back that make a name "recently priced"


@dataclass
class SessionCheck:
    session: Optional[pd.Timestamp]
    coverage: float = 0.0
    repeated: float = 0.0
    volume_coverage: Optional[float] = None
    missing: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)      # do not build a book
    notes: List[str] = field(default_factory=list)         # look, but usable

    @property
    def ok(self) -> bool:
        return not self.problems

    def lines(self) -> List[str]:
        when = f"{self.session:%Y-%m-%d}" if self.session is not None else "(none)"
        out = [f"session {when}: {self.coverage:.1%} of names have a close, "
               f"{self.repeated:.1%} repeat the previous one"
               + (f", {self.volume_coverage:.1%} have volume"
                  if self.volume_coverage is not None else "")]
        out += ["REFUSED: " + p for p in self.problems]
        out += ["note: " + n for n in self.notes]
        return out


def _recent(frame: pd.DataFrame, i: int) -> pd.Series:
    """Names priced at least once in the RECENT sessions before row i."""
    return frame.iloc[max(0, i - RECENT):i].notna().any()


def tail_coverage(frame: pd.DataFrame) -> float:
    """Share of recently-priced names present on the newest row (1.0 if unknowable)."""
    if frame is None or len(frame) < 2:
        return 1.0
    recent = _recent(frame, len(frame) - 1)
    n = int(recent.sum())
    return float((frame.iloc[-1].notna() & recent).sum() / n) if n else 1.0


def check_session(close: pd.DataFrame, spy: Optional[pd.Series] = None,
                  volume: Optional[pd.DataFrame] = None,
                  as_of: Optional[dt.date] = None,
                  now_et: Optional[dt.datetime] = None) -> SessionCheck:
    """
    Judge the newest row of `close`, already cut to the session in use.

    `as_of` names the session wanted; without it, the newest session whose
    close should exist by now.  Nothing is raised: the caller refuses.
    """
    if close is None or len(close) < 2:
        return SessionCheck(None, problems=["no price history at all"])
    now_et = now_et or _et_now()
    session = pd.Timestamp(close.index[-1])
    r = SessionCheck(session)

    want = as_of or expected_last_session(now_et)
    if session.date() < want:
        r.problems.append(f"prices end {session:%Y-%m-%d}, not {want:%Y-%m-%d} "
                          "(late provider, or a market holiday)")
    if session.date() == now_et.date() and now_et.time() < MARKET_CLOSE_ET:
        r.problems.append(f"{session:%Y-%m-%d} has not closed yet: these are intraday "
                          "prices. During market hours pin the rotation date with --as-of")

    last, prev = close.iloc[-1], close.iloc[-2]
    recent = _recent(close, len(close) - 1)
    r.coverage = tail_coverage(close)
    r.missing = sorted(recent.index[recent & last.isna()])
    if r.coverage < MIN_COVERAGE:
        r.problems.append(f"only {r.coverage:.1%} of names have a close (normal is over 99.8%): "
                          "the provider has not posted the session")
    elif r.missing:
        r.notes.append("no close for " + ", ".join(r.missing[:12]))

    both = last.notna() & prev.notna()
    if both.any():
        r.repeated = float((last[both] == prev[both]).mean())
        if both.sum() >= 20 and r.repeated > MAX_REPEATED:
            r.problems.append(f"{r.repeated:.1%} of closes are identical to the day before "
                              "(normal is under 5%): stale prices re-served")
        move = (last[both] / prev[both] - 1)
        big = move[move.abs() > BIG_MOVE]
        if len(big):
            r.notes.append("moves over 50% to look at: "
                           + ", ".join(f"{s} {v:+.0%}" for s, v in big.items()))

    if spy is not None:
        s = spy.reindex(close.index[-2:])
        if pd.isna(s.iloc[-1]) or s.iloc[-1] == s.iloc[-2]:
            r.problems.append("SPY has no new close for the session (missing, or unchanged to the "
                              "last decimal, which is genuine about once a year)")

    if volume is not None:
        v = volume.reindex(index=close.index[-1:], columns=close.columns).iloc[0]
        priced = last.notna()
        if priced.any():
            r.volume_coverage = float((v[priced] > 0).mean())
            if r.volume_coverage < MIN_COVERAGE:
                r.problems.append(f"only {r.volume_coverage:.1%} of priced names have volume")
    return r
