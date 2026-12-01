"""
Sector and industry labels for the sector cap, kept current and point-in-time.

The sector cap (CorrelationConfig.sector_cap) is only as good as its labels,
and labels go stale in three ways:

  1. NEW NAMES.  A pool rebuild adds symbols the store has never seen.  An
     unlabelled name is uncapped, so a new semiconductor would slip past the
     cap until someone noticed.
  2. RECLASSIFICATION.  Yahoo moves names between sectors (MOD went Consumer
     Cyclical -> Industrials between the pool build and 2026-11-30).
  3. DRIFT IN WHAT WAS BOUGHT.  The live runner re-derives every held sleeve
     from history on each run.  If a label changes after a rotation, a
     re-derived capped sleeve could differ from the sleeve actually bought.

The process here answers each:

  - `refresh` runs inside every live run: it fetches every pool name with no
    label, then re-fetches the stalest labels (older than `max_age_days`),
    names the model is closest to buying first, up to `limit` per run.  A
    failed lookup never erases a label; it just stays stale and is retried.
  - Every change of sector or industry is appended to `sector_changes.csv`
    and printed, so a reclassification is a visible event, not a silent one.
  - `snapshot` writes the labels in force for each signal session to
    `snapshots/sectors/`, and `LabelHistory.at(date)` answers with the
    snapshot in force on that date.  A sleeve chosen on a rotation date is
    therefore always re-derived with the labels it was chosen with -- and
    after a few years those snapshots are a point-in-time sector record the
    backtest does not have today.

`scripts/fetch_industries.py` is the full refresh, for a pool rebuild or a
quarterly sweep.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd

from .config import REPO_ROOT

LABELS_FILE = REPO_ROOT / "sector_labels.csv"
CHANGES_FILE = REPO_ROOT / "sector_changes.csv"
OVERRIDES_FILE = REPO_ROOT / "sector_overrides.csv"
#   Hand-entered labels for names Yahoo cannot classify (a new ticker, a
#   rename).  Columns symbol, sector, industry, note.  An override wins over
#   the fetched label and is never re-fetched; delete the row to hand the name
#   back to Yahoo.  Use YAHOO's vocabulary (YAHOO_SECTORS), not GICS, or the
#   name lands in a sector of its own and the cap never sees it.

YAHOO_SECTORS = ("Basic Materials", "Communication Services",
                 "Consumer Cyclical", "Consumer Defensive", "Energy",
                 "Financial Services", "Healthcare", "Industrials",
                 "Real Estate", "Technology", "Utilities")
SNAPSHOT_DIR = REPO_ROOT / "snapshots" / "sectors"
COLUMNS = ["symbol", "sector", "industry", "fetched"]
CHANGE_COLUMNS = ["date", "symbol", "old_sector", "new_sector",
                  "old_industry", "new_industry"]

SEMI_INDUSTRIES = ("Semiconductors", "Semiconductor Equipment & Materials")

# (symbol) -> {"sector": ..., "industry": ...}; raises or returns Nones on miss
Fetcher = Callable[[str], Mapping[str, Optional[str]]]


def yahoo_fetcher(symbol: str) -> Mapping[str, Optional[str]]:
    import yfinance as yf
    info = yf.Ticker(symbol).info
    return {"sector": info.get("sector"), "industry": info.get("industry")}


# --------------------------------------------------------------------------
# The store
# --------------------------------------------------------------------------

def load_labels(path: Path = LABELS_FILE) -> pd.DataFrame:
    """The label store, one row per symbol; empty frame if none yet."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"symbol": str})
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    df = df[COLUMNS].drop_duplicates("symbol", keep="last")
    return df.reset_index(drop=True)


def load_overrides(path: Path = OVERRIDES_FILE) -> pd.DataFrame:
    """Hand-entered labels; raises if a sector is not one of Yahoo's."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["symbol", "sector", "industry", "note"])
    df = pd.read_csv(path, dtype=str).dropna(subset=["symbol", "sector"])
    bad = sorted(set(df["sector"]) - set(YAHOO_SECTORS))
    if bad:
        raise ValueError(f"{Path(path).name}: {bad} are not Yahoo sectors; "
                         f"use one of {', '.join(YAHOO_SECTORS)}")
    return df


def effective_labels(path: Path = LABELS_FILE,
                     overrides_path: Path = OVERRIDES_FILE) -> pd.DataFrame:
    """The fetched store with the overrides laid on top (fetched = 'override')."""
    df = load_labels(path)
    ov = load_overrides(overrides_path)
    if ov.empty:
        return df
    ov = ov.assign(fetched="override")[COLUMNS]
    df = df[~df["symbol"].isin(set(ov["symbol"]))]
    return pd.concat([df, ov], ignore_index=True)


def save_labels(df: pd.DataFrame, path: Path = LABELS_FILE) -> None:
    df[COLUMNS].sort_values("symbol").to_csv(path, index=False)


def sector_map(df: pd.DataFrame) -> Dict[str, str]:
    """symbol -> sector, labelled names only."""
    d = df.dropna(subset=["sector"])
    return dict(zip(d["symbol"], d["sector"]))


def industry_map(df: pd.DataFrame) -> Dict[str, str]:
    d = df.dropna(subset=["industry"])
    return dict(zip(d["symbol"], d["industry"]))


def _clean(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    v = str(v).strip()
    return v or None


# --------------------------------------------------------------------------
# Refresh
# --------------------------------------------------------------------------

@dataclass
class RefreshReport:
    missing_before: List[str] = field(default_factory=list)
    stale_before: int = 0
    fetched: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    changes: List[dict] = field(default_factory=list)
    still_missing: List[str] = field(default_factory=list)
    still_stale: int = 0
    oldest_days: Optional[int] = None

    def lines(self, max_age_days: int) -> List[str]:
        new = len(set(self.fetched) & set(self.missing_before))
        out = [f"labels: {len(self.fetched)} fetched ({new} new, "
               f"{len(self.fetched) - new} refreshed), "
               f"{len(self.failed)} failed; "
               f"{self.still_stale} older than {max_age_days}d remain"
               + (f", oldest {self.oldest_days}d" if self.oldest_days is not None else "")]
        for c in self.changes:
            out.append(f"  RECLASSIFIED {c['symbol']}: {c['old_sector']} / "
                       f"{c['old_industry']}  ->  {c['new_sector']} / "
                       f"{c['new_industry']}")
        if self.still_missing:
            out.append(f"  UNLABELLED (uncapped): {', '.join(self.still_missing[:15])}"
                       + (" ..." if len(self.still_missing) > 15 else ""))
        return out


def refresh(symbols: Sequence[str], as_of: date, max_age_days: int = 90,
            limit: Optional[int] = 60, priority: Sequence[str] = (),
            fetcher: Optional[Fetcher] = None, sleep: float = 0.25,
            path: Path = LABELS_FILE, changes_path: Path = CHANGES_FILE,
            overrides_path: Path = OVERRIDES_FILE,
            ) -> RefreshReport:
    """
    Bring the labels for `symbols` up to date and write the store.

    Every unlabelled symbol is fetched (new names are never deferred).  Then
    labels older than `max_age_days` are re-fetched, `priority` symbols first
    (the names the model is closest to buying), then oldest first, until
    `limit` lookups have been spent in total.  `limit=None` fetches every
    stale label (the full sweep).

    A lookup that fails, or comes back without a sector, leaves the existing
    label untouched and its `fetched` date unchanged, so it is retried next
    run.
    """
    fetcher = fetcher or yahoo_fetcher
    as_of_ts = pd.Timestamp(as_of)
    df = load_labels(path)
    store = {r["symbol"]: dict(r) for r in df.to_dict("records")}
    overridden = set(load_overrides(overrides_path)["symbol"])
    syms = [s for s in dict.fromkeys(symbols) if s not in overridden]

    def age(sym) -> Optional[int]:
        f = store.get(sym, {}).get("fetched")
        if _clean(f) is None:
            return None
        return int((as_of_ts - pd.Timestamp(f)).days)

    missing = [s for s in syms
               if _clean(store.get(s, {}).get("sector")) is None]
    stale = [s for s in syms if s not in missing
             and (age(s) is None or age(s) > max_age_days)]
    rank = {s: i for i, s in enumerate(priority)}
    stale.sort(key=lambda s: (rank.get(s, len(rank)), -(age(s) or 10**6)))

    rep = RefreshReport(missing_before=list(missing), stale_before=len(stale))
    queue = list(missing)
    room = None if limit is None else max(0, limit - len(missing))
    queue += stale if room is None else stale[:room]

    today = as_of_ts.date().isoformat()
    for sym in queue:
        try:
            got = fetcher(sym) or {}
        except Exception:                      # noqa: BLE001 - record, retry next run
            got = {}
        sec, ind = _clean(got.get("sector")), _clean(got.get("industry"))
        if sec is None:
            rep.failed.append(sym)
            store.setdefault(sym, {"symbol": sym, "sector": None,
                                   "industry": None, "fetched": None})
        else:
            old = store.get(sym, {})
            o_sec, o_ind = _clean(old.get("sector")), _clean(old.get("industry"))
            if o_sec is not None and (o_sec, o_ind) != (sec, ind):
                rep.changes.append({"date": today, "symbol": sym,
                                    "old_sector": o_sec, "new_sector": sec,
                                    "old_industry": o_ind, "new_industry": ind})
            store[sym] = {"symbol": sym, "sector": sec, "industry": ind,
                          "fetched": today}
            rep.fetched.append(sym)
        if sleep:
            time.sleep(sleep)

    out = pd.DataFrame(list(store.values()), columns=COLUMNS)
    save_labels(out, path)
    if rep.changes:
        new_file = not Path(changes_path).exists()
        with open(changes_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CHANGE_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerows(rep.changes)

    rep.still_missing = [s for s in syms
                         if _clean(store.get(s, {}).get("sector")) is None]
    ages = [age(s) for s in syms if s not in rep.still_missing]
    rep.still_stale = sum(1 for a in ages if a is None or a > max_age_days)
    known = [a for a in ages if a is not None]
    rep.oldest_days = max(known) if known else None
    return rep


# --------------------------------------------------------------------------
# Point-in-time
# --------------------------------------------------------------------------

def snapshot(df: pd.DataFrame, symbols: Iterable[str], session,
             directory: Path = SNAPSHOT_DIR) -> Path:
    """
    The labels in force for `symbols` on the signal session.

    Keyed by SESSION, not run date, so `LabelHistory.at(rotation date)` finds
    the labels a rotation was chosen with.  Overwrites a same-session file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    d = pd.Timestamp(session).date().isoformat()
    path = directory / f"sectors_{d}.csv"
    keep = set(symbols)
    df[df["symbol"].isin(keep)][COLUMNS].sort_values("symbol").to_csv(
        path, index=False)
    return path


class LabelHistory:
    """
    `at(date)`: the sector map in force on `date`.

    The latest snapshot on or before `date`.  Before the first snapshot, the
    EARLIEST snapshot (not today's labels): that keeps the answer for an old
    date fixed as the store changes.  With no snapshots at all, `current`.
    """

    def __init__(self, current: Mapping[str, str],
                 directory: Path = SNAPSHOT_DIR):
        self.current = dict(current)
        self.snaps: Dict[pd.Timestamp, Dict[str, str]] = {}
        directory = Path(directory)
        if directory.exists():
            for p in sorted(directory.glob("sectors_*.csv")):
                d = pd.Timestamp(p.stem.split("_", 1)[1])
                self.snaps[d] = sector_map(load_labels(p))
        self.dates = sorted(self.snaps)

    def at(self, when) -> Dict[str, str]:
        if not self.dates:
            return self.current
        when = pd.Timestamp(when)
        prior = [d for d in self.dates if d <= when]
        return self.snaps[prior[-1] if prior else self.dates[0]]
