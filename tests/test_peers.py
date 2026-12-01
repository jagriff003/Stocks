"""
Tests for the 0n #1 / #3 conditionings in `momentum/peers.py`.

The one that matters is `test_no_lookahead_under_truncation`.  Peer sets are
chosen from correlations, and a peer set picked with any future data produces
a residual that looks prescient in a backtest and does not exist live.

Run:  python -m pytest tests/test_peers.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum.peers import (  # noqa: E402
    PeerConfig, news_gap, peer_return, peers_at, refresh_positions,
    residual_pullback,
)
from momentum.signals import calculate_cross_sectional_rank  # noqa: E402


def panel(seed=0, n=420, groups=3, per=6):
    """Prices in correlated groups, so 'peers' has a right answer."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    cols, rets = [], []
    for g in range(groups):
        common = rng.normal(0, 0.015, n)
        for j in range(per):
            cols.append(f"G{g}_{j}")
            rets.append(common + rng.normal(0, 0.006, n))
    r = np.column_stack(rets)
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                         columns=cols)
    gaps = rng.normal(0, 0.004, close.shape)
    open_ = close.shift(1) * np.exp(gaps)
    open_.iloc[0] = close.iloc[0]
    volume = pd.DataFrame(rng.lognormal(13, 0.3, close.shape), index=idx,
                          columns=cols)
    return close, open_, volume


CFG = PeerConfig(corr_window=120, k=4, refresh=10, min_obs=100,
                 pullback_window=40, news_window=40, vol_window=30,
                 volume_window=30)


def test_peers_are_the_group():
    close, _, _ = panel()
    rets = close.pct_change(fill_method=None)
    pos = refresh_positions(len(close), CFG)[0]
    peers = peers_at(rets, pos, CFG)
    for sym, ps in peers.items():
        assert sym not in ps
        assert len(ps) == CFG.k
        assert all(p.split("_")[0] == sym.split("_")[0] for p in ps)


def test_peers_match_brute_force_correlation():
    close, _, _ = panel(seed=3)
    rets = close.pct_change(fill_method=None)
    pos = refresh_positions(len(close), CFG)[2]
    peers = peers_at(rets, pos, CFG)
    win = rets.iloc[pos - CFG.corr_window + 1:pos + 1]
    for sym in ["G0_0", "G1_3", "G2_5"]:
        rho = {c: np.corrcoef(win[sym], win[c])[0, 1]
               for c in close.columns if c != sym}
        expect = sorted(rho, key=lambda c: -rho[c])[:CFG.k]
        assert peers[sym] == expect


def test_peer_return_matches_brute_force_mean():
    close, _, _ = panel(seed=5)
    pr, sets = peer_return(close, CFG, return_sets=True)
    r = close / close.shift(CFG.pullback_window) - 1
    refresh = sorted(sets)
    for d in [refresh[1], refresh[3] + pd.Timedelta(days=3)]:
        d = close.index[close.index >= d][0]
        rd = max(x for x in refresh if x <= d)
        for sym in ["G0_1", "G2_2"]:
            expect = r.loc[d, sets[rd][sym]].mean()
            assert pr.loc[d, sym] == pytest.approx(expect, abs=1e-12)


def test_no_lookahead_under_truncation():
    close, open_, volume = panel(seed=7)
    full_pr = peer_return(close, CFG)
    full_news = news_gap(close, open_, volume, CFG)
    for cut in (260, 331, 399):
        sub_pr = peer_return(close.iloc[:cut + 1], CFG)
        sub_news = news_gap(close.iloc[:cut + 1], open_.iloc[:cut + 1],
                            volume.iloc[:cut + 1], CFG)
        a, b = full_pr.iloc[cut], sub_pr.iloc[-1]
        assert a.notna().all()
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-12)
        np.testing.assert_allclose(full_news.iloc[cut].to_numpy(),
                                   sub_news.iloc[-1].to_numpy(), atol=1e-12)


def test_decomposition_adds_up_and_zero_peer_is_identity():
    close, _, _ = panel(seed=9)
    parts = residual_pullback(close, CFG)
    both = parts["own"].notna() & parts["peer"].notna()
    gap = (parts["peer"] + parts["resid"] - parts["own"]).where(both)
    assert float(gap.abs().max().max()) < 1e-12

    # Zero peer return: the residual ranks exactly like the raw return, which is
    # what lets the study reconcile its residual arm against the live score.
    zero = residual_pullback(close, CFG,
                             peer_ret=pd.DataFrame(0.0, index=close.index,
                                                   columns=close.columns))
    raw = close / close.shift(CFG.pullback_window) - 1
    pd.testing.assert_frame_equal(
        calculate_cross_sectional_rank(zero["resid"]),
        calculate_cross_sectional_rank(raw))


def test_news_fires_only_on_volume_spike_down_gap():
    close, open_, volume = panel(seed=11)
    d = close.index[300]
    sym = "G1_2"
    open_.loc[d, sym] = close.shift(1).loc[d, sym] * 0.90      # -10% gap
    quiet = news_gap(close, open_, volume, CFG)
    assert quiet.loc[d, sym] == 0.0            # no volume spike -> not news
    volume.loc[d, sym] *= 5
    loud = news_gap(close, open_, volume, CFG)
    assert loud.loc[d, sym] > 5.0              # many sigmas
    # stays in the window, then leaves it
    later = close.index[300 + CFG.news_window - 1]
    gone = close.index[300 + CFG.news_window]
    assert loud.loc[later, sym] == loud.loc[d, sym]
    assert loud.loc[gone, sym] < loud.loc[d, sym]
