"""Sector cap in the selection walk, its phase-in, and the label store."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from momentum.backtest import _PortfolioBuilder
from momentum.config import CorrelationConfig
from momentum.correlation import select_diversified
from momentum import sectors as seclab


SECT = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Tech",
        "E": "Energy", "F": "Energy", "G": "Health"}


def ranked(names):
    return pd.Series(np.arange(len(names), 0, -1, dtype=float), index=names)


def cfg(cap=None, **kw):
    return CorrelationConfig(enabled=True, apply_above_vix=None,
                             method="absolute", max_correlation=0.70,
                             sector_cap=cap, **kw)


def flat_corr(names, pairs=()):
    m = np.eye(len(names))
    pos = {n: i for i, n in enumerate(names)}
    for a, b, r in pairs:
        m[pos[a], pos[b]] = m[pos[b], pos[a]] = r
    return pd.DataFrame(m, index=names, columns=names)


NAMES = list("ABCDEFG")


def test_no_cap_is_the_old_walk():
    corr = flat_corr(NAMES, [("A", "B", 0.9)])
    old = select_diversified(ranked(NAMES), corr, cfg(), 4)
    new = select_diversified(ranked(NAMES), corr, cfg(), 4, sectors=SECT)
    assert old.selected == new.selected == ["A", "C", "D", "E"]
    assert new.capped == []


def test_cap_skips_a_full_sector_and_takes_the_next_best():
    t = select_diversified(ranked(NAMES), flat_corr(NAMES), cfg(2), 4,
                           sectors=SECT)
    assert t.selected == ["A", "B", "E", "F"]
    assert t.capped == [("C", "Tech"), ("D", "Tech")]


def test_cap_counts_only_names_actually_taken():
    # B is rejected on correlation, so it must not use up a Tech slot.
    corr = flat_corr(NAMES, [("A", "B", 0.9)])
    t = select_diversified(ranked(NAMES), corr, cfg(2), 4, sectors=SECT)
    assert t.selected == ["A", "C", "E", "F"]
    assert [s for s, _, _ in t.rejected] == ["B"]


def test_unlabelled_names_are_uncapped():
    secs = {k: v for k, v in SECT.items() if k not in ("C", "D")}
    t = select_diversified(ranked(NAMES), flat_corr(NAMES), cfg(2), 4,
                           sectors=secs)
    assert t.selected == ["A", "B", "C", "D"]


def test_nan_label_counts_as_unlabelled():
    secs = dict(SECT, C=float("nan"))
    t = select_diversified(ranked(NAMES), flat_corr(NAMES), cfg(2), 4,
                           sectors=secs)
    assert t.selected == ["A", "B", "C", "E"]


def test_cap_applies_without_a_correlation_matrix():
    t = select_diversified(ranked(NAMES), None, cfg(1), 3, sectors=SECT)
    assert t.selected == ["A", "E", "G"]


def test_exempt_names_still_count_toward_the_cap():
    t = select_diversified(ranked(NAMES), flat_corr(NAMES), cfg(1), 3,
                           exempt=["A", "B"], sectors=SECT)
    assert t.selected == ["A", "E", "G"]


def test_relax_fills_from_capped_names_last():
    names = list("ABCE")
    t = select_diversified(ranked(names), flat_corr(names), cfg(1), 3,
                           sectors=SECT)
    assert t.relaxed
    assert t.selected == ["A", "E", "B"]


# --- builder phase-in ------------------------------------------------------

def _builder(cap, cap_from, labels):
    idx = pd.bdate_range("2026-01-01", periods=300)
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 * np.exp(np.cumsum(
        rng.normal(0, 0.01, (len(idx), len(NAMES))), axis=0)),
        index=idx, columns=NAMES)
    scores = pd.DataFrame(np.tile(np.arange(len(NAMES), 0, -1.0),
                                  (len(idx), 1)), index=idx, columns=NAMES)
    c = replace(cfg(cap), max_correlation=0.999, sector_cap_from=cap_from)
    return _PortfolioBuilder(scores, list(NAMES), top_n=4, min_data_days=10,
                             hold_days=10, correlation_config=c, close=close,
                             sector_labels=labels), idx


def test_phase_in_leaves_earlier_selections_uncapped():
    b, idx = _builder(2, "2026-06-01", SECT)
    before = idx[idx < "2026-06-01"][-1]
    after = idx[idx >= "2026-06-01"][0]
    assert b.select_on(before)["Selected_Stocks"] == ["A", "B", "C", "D"]
    assert b.select_on(after)["Selected_Stocks"] == ["A", "B", "E", "F"]


def test_point_in_time_labels_are_used_per_date():
    class Hist:
        def at(self, d):
            # E and F are relabelled Tech from June
            return SECT if pd.Timestamp(d) < pd.Timestamp("2026-06-01") \
                else dict(SECT, E="Tech", F="Tech")
    b, idx = _builder(2, None, Hist())
    assert b.select_on(idx[50])["Selected_Stocks"] == ["A", "B", "E", "F"]
    # Tech is full after A, B; only G is left uncapped, then relax backfills C
    assert b.select_on(idx[-1])["Selected_Stocks"] == ["A", "B", "G", "C"]


# --- label store ------------------------------------------------------------

def _fetcher(table, calls):
    def f(sym):
        calls.append(sym)
        if table.get(sym) == "boom":
            raise RuntimeError("network")
        return table.get(sym, {})
    return f


def _store(tmp_path, rows):
    p = tmp_path / "labels.csv"
    pd.DataFrame(rows, columns=seclab.COLUMNS).to_csv(p, index=False)
    return p


def test_refresh_fetches_new_names_even_past_the_limit(tmp_path):
    p = _store(tmp_path, [])
    calls = []
    rep = seclab.refresh(["X", "Y"], date(2026, 12, 1), limit=0, sleep=0,
                         fetcher=_fetcher({"X": {"sector": "Tech", "industry": "Semis"},
                                           "Y": {"sector": "Energy"}}, calls),
                         path=p, changes_path=tmp_path / "ch.csv")
    assert calls == ["X", "Y"]
    got = seclab.load_labels(p).set_index("symbol")
    assert got.loc["X", "sector"] == "Tech" and got.loc["X", "fetched"] == "2026-12-01"
    assert rep.still_missing == []


def test_refresh_stale_priority_first_then_oldest(tmp_path):
    p = _store(tmp_path, [
        ["A", "Tech", "i", "2026-01-01"],
        ["B", "Tech", "i", "2026-02-01"],
        ["C", "Tech", "i", "2026-03-01"],
        ["D", "Tech", "i", "2026-11-30"],      # fresh
    ])
    calls = []
    seclab.refresh(list("ABCD"), date(2026, 12, 1), max_age_days=90, limit=2,
                   priority=["C"], sleep=0,
                   fetcher=_fetcher({s: {"sector": "Tech", "industry": "i"}
                                     for s in "ABCD"}, calls),
                   path=p, changes_path=tmp_path / "ch.csv")
    assert calls == ["C", "A"]


def test_failed_lookup_keeps_the_label_and_its_age(tmp_path):
    p = _store(tmp_path, [["A", "Tech", "i", "2026-01-01"],
                          ["B", "Tech", "i", "2026-01-01"]])
    calls = []
    rep = seclab.refresh(["A", "B"], date(2026, 12, 1), sleep=0,
                         fetcher=_fetcher({"A": "boom", "B": {}}, calls),
                         path=p, changes_path=tmp_path / "ch.csv")
    got = seclab.load_labels(p).set_index("symbol")
    assert list(got["sector"]) == ["Tech", "Tech"]
    assert list(got["fetched"]) == ["2026-01-01", "2026-01-01"]
    assert sorted(rep.failed) == ["A", "B"] and rep.still_stale == 2


def test_reclassification_is_logged(tmp_path):
    p = _store(tmp_path, [["MOD", "Consumer Cyclical", "Auto Parts", "2026-01-01"]])
    ch = tmp_path / "ch.csv"
    rep = seclab.refresh(["MOD"], date(2026, 12, 1), sleep=0,
                         fetcher=_fetcher({"MOD": {"sector": "Industrials",
                                                   "industry": "Machinery"}}, []),
                         path=p, changes_path=ch)
    assert len(rep.changes) == 1
    log = pd.read_csv(ch)
    assert log.iloc[0]["old_sector"] == "Consumer Cyclical"
    assert log.iloc[0]["new_sector"] == "Industrials"


def test_overrides_win_and_are_never_fetched(tmp_path):
    p = _store(tmp_path, [["FISV", None, None, None],
                          ["A", "Tech", "i", "2026-01-01"]])
    ov = tmp_path / "ov.csv"
    pd.DataFrame([["FISV", "Technology", "Information Technology Services",
                   "James, via Schwab"]],
                 columns=["symbol", "sector", "industry", "note"]).to_csv(ov, index=False)
    calls = []
    rep = seclab.refresh(["FISV", "A"], date(2026, 12, 1), sleep=0,
                         fetcher=_fetcher({"A": {"sector": "Tech", "industry": "i"}}, calls),
                         path=p, changes_path=tmp_path / "ch.csv", overrides_path=ov)
    assert calls == ["A"] and rep.still_missing == []
    eff = seclab.effective_labels(p, ov).set_index("symbol")
    assert eff.loc["FISV", "sector"] == "Technology"
    assert eff.loc["FISV", "fetched"] == "override"


def test_override_must_use_yahoo_sector_names(tmp_path):
    ov = tmp_path / "ov.csv"
    pd.DataFrame([["FISV", "Information Technology", "x", ""]],
                 columns=["symbol", "sector", "industry", "note"]).to_csv(ov, index=False)
    with pytest.raises(ValueError, match="not Yahoo sectors"):
        seclab.load_overrides(ov)


def test_label_history_lookup(tmp_path):
    d = tmp_path / "snaps"
    base = pd.DataFrame([["A", "Tech", "i", "x"]], columns=seclab.COLUMNS)
    seclab.snapshot(base, ["A"], "2026-12-08", directory=d)
    seclab.snapshot(base.assign(sector="Energy"), ["A"], "2026-12-22",
                    directory=d)
    h = seclab.LabelHistory({"A": "Health"}, directory=d)
    assert h.at("2026-12-01") == {"A": "Tech"}      # before first: earliest
    assert h.at("2026-12-08") == {"A": "Tech"}
    assert h.at("2026-12-21") == {"A": "Tech"}
    assert h.at("2026-12-22") == {"A": "Energy"}
    assert seclab.LabelHistory({"A": "Health"},
                               directory=tmp_path / "none").at("2027") == {"A": "Health"}
