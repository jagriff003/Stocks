"""
Tests for the price check and the recorded held sleeves.

Both replay 2026-12-22: Yahoo had closes for 3 of 749 names six hours after the
bell, and had dropped IRDM's history after its takeover, so a rebuild of the
sleeves put MU and AVT in IRDM's places.

Run:  python -m pytest tests/test_pricecheck.py -v
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum import heldbook as hb  # noqa: E402
from momentum import pricecheck as pc  # noqa: E402

NIGHT = dt.datetime(2026, 12, 22, 21, 45)          # ET, after the close
NOON_AFTER = dt.datetime(2026, 12, 23, 12, 0)      # the trade day, market open


def panel(end="2026-12-22", n=300, days=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=days)
    c = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, .02, (days, n)), axis=0)),
                     index=idx, columns=[f"N{i:03d}" for i in range(n)])
    spy = pd.Series(700 + np.arange(days, dtype=float), index=idx)
    return c, spy, pd.DataFrame(1e6, index=idx, columns=c.columns)


def test_a_complete_session_passes():
    c, spy, v = panel()
    r = pc.check_session(c, spy, v, now_et=NIGHT)
    assert r.ok and r.coverage == 1.0 and not r.notes


def test_dec_22_is_refused():
    c, spy, v = panel()
    c.iloc[-1, 3:] = np.nan                         # volumes posted, closes not
    r = pc.check_session(c, spy, v, now_et=NIGHT)
    assert not r.ok and "has not posted" in " ".join(r.problems)
    assert pc.tail_coverage(c) < pc.MIN_COVERAGE    # what stops the loaders caching it


def test_a_missing_spy_close_is_not_hidden_by_the_forward_fill():
    c, spy, v = panel()
    spy.iloc[-1] = np.nan
    assert "SPY" in " ".join(pc.check_session(c, spy.ffill(), v, now_et=NIGHT).problems)


def test_yesterday_served_again_is_refused():
    c, spy, v = panel()
    c.iloc[-1] = c.iloc[-2]
    assert "stale prices" in " ".join(pc.check_session(c, spy, v, now_et=NIGHT).problems)


def test_a_missing_session_is_refused():
    c, spy, v = panel(end="2026-12-21")
    assert "prices end 2026-12-21" in " ".join(pc.check_session(c, spy, v, now_et=NIGHT).problems)


def test_market_hours_need_the_pinned_date():
    c, spy, v = panel(end="2026-12-23")
    assert "--as-of" in " ".join(pc.check_session(c, spy, v, now_et=NOON_AFTER).problems)
    # pinned to the rotation close, the same morning is fine
    cut = c.loc[:"2026-12-22"]
    assert pc.check_session(cut, spy, v, as_of=dt.date(2026, 12, 22), now_et=NOON_AFTER).ok
    # but not if that close is still missing
    gap = cut.copy()
    gap.iloc[-1, 3:] = np.nan
    assert not pc.check_session(gap, spy, v, as_of=dt.date(2026, 12, 22), now_et=NOON_AFTER).ok


def test_one_departed_name_and_one_big_move_are_notes():
    c, spy, v = panel()
    c.iloc[-3:, 0] = np.nan                         # taken over three sessions ago
    c.iloc[-1, 1] = c.iloc[-2, 1] * 0.4
    r = pc.check_session(c, spy, v, now_et=NIGHT)
    assert r.ok and "N000" in r.notes[0] and "N001" in r.notes[1]


def test_missing_volume_is_refused():
    c, spy, v = panel()
    v.iloc[-1, :100] = np.nan
    assert "volume" in " ".join(pc.check_session(c, spy, v, now_et=NIGHT).problems)


# --- held sleeves -------------------------------------------------------------

SETUP = {"anchor": "2026-09-15", "every_weeks": 2, "tranches": 4, "top_n": 8}
S0 = ["GEO", "CAKE", "RHI", "WT", "MAN", "IRDM", "DK", "PTEN"]
S1 = ["PTEN", "WT", "CXW", "DK", "EQNR", "CF", "CGAU", "MU"]
S2 = ["MAN", "ROST", "OII", "STX", "WKC", "GEO", "AXGN", "CROX"]
PRIOR = dict(SETUP, last_rotation={"sleeves": {
    "0": {"selected": "2026-11-24", "names": S0},
    "1": {"selected": "2026-12-08", "names": S1},
    "2": {"selected": "2026-10-27", "names": S2}}})
SELECTED = {0: pd.Timestamp("2026-11-24"), 1: pd.Timestamp("2026-12-08"), 2: pd.Timestamp("2026-12-22")}
NEW2 = [f"X{i}" for i in range(8)]
REBUILT = {0: [n for n in S0 if n != "IRDM"] + ["MU"], 1: S1, 2: NEW2}


def test_irdm_becomes_rklb_and_the_rebuild_does_not_replace_it():
    out, lines, odd = hb.keep_recorded(REBUILT, SELECTED, PRIOR, SETUP, hb.load_actions("2026-12-22"))
    assert out[0] == [("RKLB" if n == "IRDM" else n) for n in S0]
    assert out[1] == S1 and out[2] == NEW2          # untouched; the rotated sleeve is today's pick
    assert any("RKLB" in x for x in lines) and not odd
    # the next run starts from a book that already says RKLB
    later = dict(PRIOR, last_rotation={"sleeves": {"0": {"selected": "2026-11-24", "names": out[0]}}})
    again, _, odd = hb.keep_recorded(REBUILT, SELECTED, later, SETUP, hb.load_actions("2027-01-05"))
    assert again[0] == out[0] and not odd


def test_an_unexplained_difference_is_reported_and_the_record_still_wins():
    out, _, odd = hb.keep_recorded(REBUILT, SELECTED, PRIOR, SETUP, hb.load_actions("2026-12-01"))
    assert out[0] == S0 and len(odd) == 1


def test_another_setup_is_not_compared():
    out, _, _ = hb.keep_recorded(REBUILT, SELECTED, PRIOR, dict(SETUP, top_n=4), hb.load_actions("2026-12-22"))
    assert out == REBUILT
