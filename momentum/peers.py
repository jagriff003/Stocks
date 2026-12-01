"""
Why did it pull back?  Two pre-registered conditionings of Track J's pullback
(TODO 0n #1 and #3), built from the price, open and volume panels only.

#3  STOCK-SPECIFIC vs PEER-WIDE  (the "pairs trading" idea, generalized)

    A pairs trade buys the laggard of two names that normally move together
    and waits for it to catch up.  The cross-sectional generalization replaces
    the one partner with a basket of empirical peers: the `k` names whose daily
    returns were most correlated with this one's over the trailing year.

        peer_ret  = mean over peers of their own `pullback_window` return
        resid_ret = own return - peer_ret

    Track J's pullback term ranks the RAW 3-month return, so it rewards a whole
    group dipping together as much as one name lagging its group.  The
    literature says those two parts behave oppositely: the stock-specific part
    reverts (Da, Liu & Schaumburg 2014), the group part tends to continue
    (industry momentum; Chen, Chen, Chen & Li 2019 find pairs profits are
    largely the two combined).  Peers are found EMPIRICALLY rather than from
    sector labels because FINDINGS measured labels as a poor guide to
    co-movement (V and STT, both Financials, correlate at 0.02).

#1  NEWS vs NO NEWS

    After a move with news, prices tend to drift on; without news they tend to
    revert (Chan 2003).  Pairs divergences caused by one name's own news are the
    ones that do not converge (Engelberg, Gao & Jagannathan 2009).  The proxy
    for "news" is a large DOWNWARD overnight gap on abnormal volume inside the
    pullback window:

        gap      = open_t / close_{t-1} - 1, net of that day's cross-sectional
                   median gap (so a market-wide gap is not read as news)
        size     = -gap / sigma, sigma the name's trailing daily volatility
                   known BEFORE the gap day
        news     = the largest such size in the window, counting only days
                   whose volume is at least `vol_mult` x the trailing median

    Zero for a name whose pullback had no such day.

CAUSALITY

Every quantity at date t uses data through the close of t only.  Peer sets are
recomputed every `refresh` sessions on a schedule anchored at the panel's FIRST
row, so truncating the panel at the end cannot move a refresh date - the
property `tests/test_peers.py` checks.  A peer set chosen from full-sample
correlations would leak, and would look brilliant in a backtest.

NOTHING HERE IS IN PRODUCTION.  If a term graduates, its parameters move into
the live configuration with everything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from .signals import calculate_cross_sectional_rank


@dataclass
class PeerConfig:
    """Every window and threshold in the two conditionings.  None is fitted."""

    # --- #3 peers ---
    corr_window: int = 252      # trailing daily returns used to find peers
    k: int = 20                 # peers per name
    refresh: int = 21           # sessions between peer-set recomputes
    min_obs: int = 200          # returns a name needs in the window to take part
    pullback_window: int = 63   # matches ReversalConfig.short_window

    # --- #1 news ---
    news_window: int = 63       # the pullback window the gap must fall inside
    vol_window: int = 60        # trailing daily vol, for gap size in sigmas
    volume_window: int = 50     # trailing median volume, for the spike test
    vol_mult: float = 2.0       # volume multiple that marks a "news" day


# --------------------------------------------------------------------------
# #3  Empirical peers
# --------------------------------------------------------------------------

def refresh_positions(n_rows: int, cfg: PeerConfig) -> List[int]:
    """
    Row positions at which peer sets are recomputed.

    Anchored at row 0 and stepping by `refresh`, so the schedule depends only on
    where the panel STARTS.  The first refresh is the first row with a full
    correlation window behind it.
    """
    first = cfg.corr_window
    if first >= n_rows:
        return []
    start = int(np.ceil(first / cfg.refresh) * cfg.refresh)
    return list(range(start, n_rows, cfg.refresh))


def peers_at(returns: pd.DataFrame, pos: int, cfg: PeerConfig
             ) -> Dict[str, List[str]]:
    """
    The `k` most-correlated names for every eligible name, using daily returns
    in rows (pos - corr_window, pos], i.e. ending at and including `pos`.

    Pairwise-complete correlation, the same convention as the correlation
    filter's `RollingCorrelation`.  A name needs `min_obs` returns in the window
    to take part, either as a subject or as a peer.
    """
    win = returns.iloc[pos - cfg.corr_window + 1:pos + 1]
    usable = win.columns[win.notna().sum() >= cfg.min_obs]
    if len(usable) <= cfg.k:
        return {}
    corr = win[usable].corr(min_periods=cfg.min_obs).to_numpy(copy=True)
    np.fill_diagonal(corr, -np.inf)
    corr = np.where(np.isnan(corr), -np.inf, corr)
    # argpartition then sort the k, so ties and order are deterministic.
    idx = np.argpartition(-corr, cfg.k, axis=1)[:, :cfg.k]
    out = {}
    names = np.asarray(usable)
    for i, sym in enumerate(names):
        row = idx[i]
        row = row[np.argsort(-corr[i, row], kind="stable")]
        row = row[np.isfinite(corr[i, row])]
        out[str(sym)] = [str(names[j]) for j in row]
    return out


def peer_weights(peers: Dict[str, List[str]], columns: pd.Index
                 ) -> np.ndarray:
    """Row-stochastic (n x n) matrix: W[i, j] = 1/k if j is a peer of i."""
    pos = {c: i for i, c in enumerate(columns)}
    w = np.zeros((len(columns), len(columns)))
    for sym, ps in peers.items():
        if sym not in pos or not ps:
            continue
        for p in ps:
            w[pos[sym], pos[p]] = 1.0 / len(ps)
    return w


def peer_return(close: pd.DataFrame, cfg: PeerConfig,
                return_sets: bool = False):
    """
    Mean `pullback_window` return of each name's peers, per date.

    Peer sets come from the most recent refresh at or before the date.  Peers
    with no return that day are dropped from the mean rather than counted as
    zero; a name whose peers have no returns at all gets NaN.
    """
    px = close.astype(float)
    rets = px.pct_change(fill_method=None)
    r_pb = px / px.shift(cfg.pullback_window) - 1.0

    out = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    sets = {}
    refreshes = refresh_positions(len(px), cfg)
    for n, pos in enumerate(refreshes):
        end = refreshes[n + 1] if n + 1 < len(refreshes) else len(px)
        peers = peers_at(rets, pos, cfg)
        sets[px.index[pos]] = peers
        if not peers:
            continue
        w = peer_weights(peers, px.columns)
        block = r_pb.iloc[pos:end].to_numpy()
        have = np.isfinite(block)
        num = np.where(have, block, 0.0) @ w.T
        den = have.astype(float) @ w.T
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(den > 0, num / den, np.nan)
        # Names with no peer set this refresh stay NaN.
        val[:, w.sum(axis=1) == 0] = np.nan
        out.iloc[pos:end] = val

    return (out, sets) if return_sets else out


def residual_pullback(close: pd.DataFrame, cfg: PeerConfig,
                      peer_ret: pd.DataFrame = None) -> Dict[str, pd.DataFrame]:
    """
    The raw pullback-window return split into peer and stock-specific parts.

    In log terms so the two parts add exactly to the whole:

        own   = log(1 + r_own)
        peer  = log(1 + r_peer)
        resid = own - peer
    """
    px = close.astype(float)
    r_own = px / px.shift(cfg.pullback_window) - 1.0
    if peer_ret is None:
        peer_ret = peer_return(close, cfg)
    own = np.log1p(r_own)
    peer = np.log1p(peer_ret)
    return {"own": own, "peer": peer, "resid": own - peer}


# --------------------------------------------------------------------------
# #1  News-driven pullback
# --------------------------------------------------------------------------

def news_gap(close: pd.DataFrame, open_: pd.DataFrame, volume: pd.DataFrame,
             cfg: PeerConfig) -> pd.DataFrame:
    """
    Largest market-adjusted downward overnight gap, in the name's own sigmas,
    on an abnormal-volume day inside the trailing `news_window`.  0 if none.
    """
    c = close.astype(float)
    o = open_.reindex_like(c).astype(float)
    v = volume.reindex_like(c).astype(float)

    gap = o / c.shift(1) - 1.0
    gap = gap.sub(gap.median(axis=1), axis=0)            # net of the market
    sigma = c.pct_change(fill_method=None).rolling(
        cfg.vol_window, min_periods=cfg.vol_window // 2).std().shift(1)
    size = (-gap / sigma.replace(0.0, np.nan)).clip(lower=0.0)

    base_vol = v.rolling(cfg.volume_window,
                         min_periods=cfg.volume_window // 2).median().shift(1)
    spike = v >= cfg.vol_mult * base_vol

    gated = size.where(spike & size.notna(), 0.0)
    # A name with no price yet stays NaN rather than reading as "no news".
    gated = gated.where(c.notna())
    return gated.rolling(cfg.news_window, min_periods=1).max().where(c.notna())


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------

def rank(frame: pd.DataFrame) -> pd.DataFrame:
    """The repo's outlier-robust cross-sectional rank, unit variance."""
    return calculate_cross_sectional_rank(frame)
