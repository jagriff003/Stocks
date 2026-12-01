"""
TODO 0n #3 and #1, plus 0e: does asking WHY a name pulled back improve Track J,
and does a sector cap do the diversification job more directly?

THE IDEA (James, 2026-11-30, from the pairs-trading literature)

Track J buys strong names that pulled back.  It measures the pullback against
the whole pool, so a SECTOR dipping together scores as well as one name lagging
its own group.  The pairs-trading literature says those behave oppositely: the
stock-specific part reverts, the group part continues.  If so, measuring the
pullback against each name's empirical peers should sharpen the signal and,
as a by-product, stop the score buying a whole sector at once (the 2016
all-miners book; five semiconductors in the 2026-10-13 sleeve).

ARMS, PRE-REGISTERED (one family, so the multiplicity load is counted)

  base          z(-flip) + z(range_pos)                 the live Track J score
  P3  resid     flip built on the peer-RESIDUAL return  peer part ignored
  P3b resid+pm  P3, plus the peer part as momentum      peer part rewarded (+1)
  N1  news      base, minus a news-gap penalty          news part penalized (-1)
  P3+N1         P3, minus the news-gap penalty          both
  cap2 / cap3   base, at most 2 / 3 names per Yahoo sector per sleeve   (0e)
  P3 cap3       P3 with the cap, in case the two compose

Weights are +1 / -1 by construction, the same convention as the live score;
nothing is fitted.  Peer, news and cap parameters are configurable and were
fixed before the first run.

HOW IT IS JUDGED (the 0n standard)

  Stage 1  information: does each conditioning add to the existing score's IC
           (partial IC, conditional on base), and does the full new score beat
           base's IC date by date, in BOTH halves of the record?
  Stage 2  portfolio: the live configuration exactly (4 sleeves, calendar,
           Tuesday, 0.70 correlation filter, per-name costs), across 10
           rotation phases.  CAGR first, Sharpe no worse; drawdown reported as
           the fortitude number, not as a verdict.  Sector and semiconductor
           share reported because diversification is why this was asked.

VALIDATION, run first; nothing is reported if any check fails

  1  the base arm on the live phase reproduces `trackj_portfolio_performance.csv`
     (written by run_live_trackj.py) day by day
  2  P3 with peer returns forced to zero equals the live score exactly
  3  the sector-capped builder with a non-binding cap reproduces production's
     selections on every rotation date
  4  no look-ahead: peer and news terms recomputed on a truncated panel match
  5  peer sets match a brute-force correlation on sampled names

Run:  python scripts/analyze_peer_pullback.py
      python scripts/analyze_peer_pullback.py --stage ic
      python scripts/analyze_peer_pullback.py --phases 4 --k 10
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum.backtest import _PortfolioBuilder, simulate_portfolio
from momentum.correlation import RollingCorrelation
from momentum.data import PriceData
from momentum.liquidity import (LiquidityConfig, apply_tradable,
                                slippage_panel, tradable_mask)
from momentum.metrics import calculate_performance_metrics
from momentum.peers import (PeerConfig, news_gap, peer_return, peers_at,
                            rank, refresh_positions, residual_pullback)
from momentum.restrictions import check_symbols
from momentum.reversal import ReversalConfig, build_terms, composite
from momentum.schedule import TUESDAY, rotation_dates, sleeve_assignment
from momentum.strategy import compute_scores
from momentum.universe import defensive_symbols

from scripts.analyze_ranker_ic import forward_returns, ic_stats, row_spearman
from scripts.analyze_reversal_backtest import load_volume
from scripts.analyze_reversal_ic import NON_EQUITY, load_pool_panel, pool_symbols
from scripts.run_live_trackj import build_config

POOL_FILE = "random_pool.csv"
LIVE_PERF = "trackj_portfolio_performance.csv"
OUT_IC = "trackj_peer_ic.csv"
OUT_PHASES = "trackj_peer_phases.csv"
OUT_WINDOWS = "trackj_peer_windows.csv"
OUT_SECTORS = "trackj_peer_sectors.csv"

SEMI_INDUSTRIES = {"Semiconductors", "Semiconductor Equipment & Materials"}


class ValidationFailure(RuntimeError):
    pass


# ==========================================================================
# Panel, exactly as run_live_trackj.py builds it
# ==========================================================================

def load_live_panel(args):
    defensive = set(defensive_symbols())
    syms = pool_symbols(POOL_FILE, verbose=False)
    raw = sorted(set(pd.read_csv(REPO_ROOT / POOL_FILE)["symbol"].dropna())
                 - NON_EQUITY)
    prices = load_pool_panel(raw + sorted(defensive), start=args.start,
                             use_cache=not args.no_cache, verbose=False)
    allowed = set(syms) | defensive
    keep = [c for c in prices.close.columns if c in allowed]
    prices = PriceData(close=prices.close[keep], open_=prices.open_[keep],
                       spy=prices.spy, vix=prices.vix)
    volume = load_volume(raw + sorted(defensive), start=args.start,
                         use_cache=not args.no_cache, verbose=False)
    volume = volume.reindex(index=prices.close.index,
                            columns=prices.close.columns)
    check_symbols(list(prices.close.columns), "peer study panel")
    if args.as_of:
        prices = PriceData(close=prices.close.loc[:args.as_of],
                           open_=prices.open_.loc[:args.as_of],
                           spy=prices.spy, vix=prices.vix)
        volume = volume.loc[:args.as_of]
    return prices, volume, defensive


# ==========================================================================
# Scores
# ==========================================================================

def build_scores(prices, volume, rcfg, pcfg, ranking):
    """Every arm's raw score panel (before the tradable screen)."""
    close = prices.close
    norm = rcfg.normalize
    terms = build_terms(close, rcfg)
    pull_cfg = replace(rcfg, turn_weight=-1.0, strength_weight=0.0,
                       room_weight=1.0)
    base = composite(terms, pull_cfg, "flip").reindex_like(ranking)

    px = close.astype(float)
    long_ret = px.shift(rcfg.long_skip) / px.shift(rcfg.long_window) - 1.0

    t0 = time.time()
    pr = peer_return(close, pcfg)
    print(f"  peer returns: {time.time() - t0:.0f}s, "
          f"{len(refresh_positions(len(close), pcfg))} refreshes", flush=True)
    parts = residual_pullback(close, pcfg, pr)
    news = news_gap(close, prices.open_, volume, pcfg)

    def resid_score(resid):
        flip_r = rank(resid) - rank(long_ret)
        # The strength term is carried at weight 0 because production carries
        # it: 0 x NaN is NaN, so the live score is blank wherever strength_t
        # is (87 cells over the record).  Mirroring that keeps every arm on
        # exactly the live score's coverage, so arms differ only in the term
        # under test.  Validation check 2 found it.
        return (pull_cfg.turn_weight * norm(flip_r)
                + pull_cfg.strength_weight * norm(terms["strength_t"])
                + pull_cfg.room_weight * norm(terms["range_pos"]))

    p3 = resid_score(parts["resid"])
    peer_mom = norm(rank(parts["peer"]))
    news_pen = norm(rank(news))

    scores = {
        "base": base,
        "P3 resid": p3.reindex_like(ranking),
        "P3b resid+pm": (p3 + peer_mom).reindex_like(ranking),
        "N1 news": (base - news_pen).reindex_like(ranking),
        "P3+N1": (p3 - news_pen).reindex_like(ranking),
    }
    components = {
        "-resid (stock-specific pullback)": -parts["resid"],
        "+peer (group momentum)": parts["peer"],
        "-news (gap on volume)": -news,
        "-own (raw pullback)": -parts["own"],
    }
    return scores, components, parts, pr, news, resid_score, base


# ==========================================================================
# Sector cap: production's walk, plus a per-sector count
# ==========================================================================

class SectorCappedBuilder(_PortfolioBuilder):
    """
    `select_diversified`'s walk with one more rule: skip a candidate whose
    sector already has `cap` names in this sleeve.  Validated against the
    production builder with a non-binding cap before any result is reported.
    """

    def __init__(self, *a, sectors=None, cap=None, **kw):
        super().__init__(*a, **kw)
        self.sectors = sectors or {}
        self.cap = cap

    def pick_momentum(self, ranked, date, n, offset=0):
        if self.cap is None:
            return super().pick_momentum(ranked, date, n, offset)
        if offset:
            raise ValueError("rank offset is not used by Track J")
        corr = self.rolling_corr.at(date) if self.correlation_open(date) else None
        cfg = self.correlation_config
        thr = cfg.max_correlation
        if cfg.method != "absolute":
            raise ValueError("cap walk supports the absolute rule only")
        # Production's exemption rule, verbatim from `pick_momentum`.
        exempt = ()
        if not cfg.apply_to_defensive:
            if self.graduated_config is not None:
                exempt = self.graduated_config.defensive_symbols
            elif self.vix_config is not None:
                exempt = self.vix_config.defensive_symbols
        exempt = set(tuple(exempt)
                     + tuple(getattr(cfg, "exempt_symbols", ()) or ()))
        selected, counts = [], {}
        for sym in ranked.index:
            if len(selected) >= n:
                break
            sec = self.sectors.get(sym)
            if sec is not None and counts.get(sec, 0) >= self.cap:
                continue
            if (corr is not None and sym not in exempt
                    and sym in corr.index):
                bad = False
                for h in selected:
                    if h in exempt or h not in corr.columns:
                        continue
                    rho = corr.at[sym, h]
                    if pd.notna(rho) and rho > thr:
                        bad = True
                        break
                if bad:
                    continue
            selected.append(sym)
            if sec is not None:
                counts[sec] = counts.get(sec, 0) + 1
        if len(selected) < n:
            raise ValidationFailure(
                f"sector cap {self.cap} could not fill {n} names on {date}")
        return selected, None


def make_builder(scored, prices, cfg, shared_corr, sectors=None, cap=None):
    b = SectorCappedBuilder(
        scored, price_columns=list(prices.close.columns),
        top_n=cfg.top_n, min_data_days=cfg.min_data_days,
        hold_days=cfg.hold_days, vix_data=prices.vix, vix_config=cfg.vix,
        base_composite_scores=None, velocity_config=cfg.velocity,
        correlation_config=cfg.correlation, graduated_config=cfg.graduated_vix,
        exit_config=None, close=prices.close, rank_offset=cfg.rank_offset,
        rank_offset_scope=cfg.rank_offset_scope,
        monitor_symbols=cfg.monitor_symbols, sectors=sectors, cap=cap)
    # One correlation cache shared by every arm: same matrices, computed once.
    b.rolling_corr = shared_corr
    return b


def simulate_calendar(builder, scored, prices, cfg, rot, tranches, slip):
    """The calendar simulation in run_live_trackj.py, step for step."""
    assign = sleeve_assignment(rot, tranches)
    rets, turn, picks_by_sleeve = [], 0.0, {}
    for j in range(tranches):
        mine = [d for d in rot if assign[d] == j]
        picks = {}
        for d in mine:
            rec = builder.select_on(d)
            if rec:
                picks[d] = list(rec["Selected_Stocks"])
        if not picks:
            continue
        picks_by_sleeve[j] = picks
        tgt = pd.Series({d: picks[d] for d in sorted(picks)}, dtype=object)
        tgt = tgt.reindex(prices.close.index).ffill().dropna()
        r = simulate_portfolio(tgt, prices.close, prices.open_,
                               execution=cfg.execution, sizing=cfg.sizing,
                               scores=scored, slippage_by_symbol=slip)
        rets.append(r.returns.rename(f"s{j}"))
        turn += r.turnover.get("annual_turnover", np.nan)
    combined = pd.concat(rets, axis=1).mean(axis=1).dropna()
    return combined, turn / tranches, picks_by_sleeve


# ==========================================================================
# Book composition
# ==========================================================================

def composition(picks_by_sleeve, sectors, industries) -> dict:
    """Sleeve- and combined-book sector shares over every rotation."""
    events = sorted((d, j, names) for j, p in picks_by_sleeve.items()
                    for d, names in p.items())
    latest, sleeve_max, comb_max, tech, semi, eff = {}, [], [], [], [], []
    for d, j, names in events:
        secs = pd.Series([sectors.get(n, "?") for n in names])
        sleeve_max.append(secs.value_counts().iloc[0] / len(names))
        latest[j] = names
        if len(latest) < len(picks_by_sleeve):
            continue
        slots = [n for v in latest.values() for n in v]
        s = pd.Series([sectors.get(n, "?") for n in slots]).value_counts(
            normalize=True)
        comb_max.append(s.iloc[0])
        tech.append(s.get("Technology", 0.0))
        eff.append(1.0 / float((s ** 2).sum()))
        if industries:
            semi.append(np.mean([industries.get(n) in SEMI_INDUSTRIES
                                 for n in slots]))
    sm = np.array(sleeve_max)
    return {
        "sleeve max-sector share": float(sm.mean()),
        "sleeves >=50% one sector": float((sm >= 0.5).mean()),
        "sleeves >=75% one sector": float((sm >= 0.75).mean()),
        "book max-sector share": float(np.mean(comb_max)),
        "book worst max-sector": float(np.max(comb_max)),
        "book effective sectors": float(np.mean(eff)),
        "book Technology share": float(np.mean(tech)),
        "book semis share": float(np.mean(semi)) if semi else np.nan,
        "book semis worst": float(np.max(semi)) if semi else np.nan,
    }


# ==========================================================================
# Validation
# ==========================================================================

def check_live_reconciliation(combined, tol=1e-10) -> str:
    live = pd.read_csv(REPO_ROOT / LIVE_PERF, parse_dates=["Date"]
                       ).set_index("Date")["Portfolio_Return"]
    idx = live.index.intersection(combined.index)
    if len(idx) < 0.98 * len(live):
        raise ValidationFailure(
            f"live series has {len(live)} days, only {len(idx)} overlap")
    gap = float((live.loc[idx] - combined.loc[idx]).abs().max())
    if not np.isfinite(gap) or gap > tol:
        raise ValidationFailure(
            f"base arm does not reproduce {LIVE_PERF}: max daily gap "
            f"{gap:.3e} (tol {tol:.0e}).  Re-run run_live_trackj.py on the same "
            f"cache, or pass the --as-of it used.")
    return (f"{len(idx):,} days, {idx[0]:%Y-%m-%d}..{idx[-1]:%Y-%m-%d}, "
            f"max daily gap {gap:.2e} (tol {tol:.0e})")


def check_zero_peer_identity(resid_score, prices, pcfg, base) -> str:
    zero = pd.DataFrame(0.0, index=prices.close.index,
                        columns=prices.close.columns)
    parts = residual_pullback(prices.close, pcfg, peer_ret=zero)
    got = resid_score(parts["resid"]).reindex_like(base)
    both = got.notna() | base.notna()
    gap = float((got - base).where(both).abs().max().max())
    nan_mismatch = int((got.isna() != base.isna()).sum().sum())
    if nan_mismatch or not np.isfinite(gap) or gap > 1e-12:
        raise ValidationFailure(
            f"zero-peer P3 != live score: gap {gap:.3e}, "
            f"{nan_mismatch} NaN mismatches")
    return f"max gap {gap:.1e}, 0 NaN mismatches over {int(both.sum().sum()):,} cells"


def check_cap_parity(scored, prices, cfg, corr, rot, sectors) -> str:
    prod = make_builder(scored, prices, cfg, corr)            # cap=None
    capped = make_builder(scored, prices, cfg, corr, sectors, cap=cfg.top_n)
    n = 0
    for d in rot:
        a, b = prod.select_on(d), capped.select_on(d)
        if (a is None) != (b is None):
            raise ValidationFailure(f"cap parity: fill differs on {d:%Y-%m-%d}")
        if a is None:
            continue
        if list(a["Selected_Stocks"]) != list(b["Selected_Stocks"]):
            raise ValidationFailure(
                f"cap parity: {d:%Y-%m-%d} production {a['Selected_Stocks']} "
                f"vs capped walk {b['Selected_Stocks']}")
        n += 1
    return f"identical selections on all {n} rotation dates"


def check_truncation(prices, volume, pcfg, rng, n_dates=3) -> str:
    close = prices.close
    full_pr = peer_return(close, pcfg)
    full_news = news_gap(close, prices.open_, volume, pcfg)
    worst_pr = worst_news = 0.0
    compared = 0
    for _ in range(n_dates):
        i = int(rng.integers(int(len(close) * 0.6), len(close) - 1))
        sub_pr = peer_return(close.iloc[:i + 1], pcfg)
        sub_news = news_gap(close.iloc[:i + 1], prices.open_.iloc[:i + 1],
                            volume.iloc[:i + 1], pcfg)
        a, b = full_pr.iloc[i], sub_pr.iloc[-1]
        both = a.notna() & b.notna()
        if (a.notna() != b.notna()).any():
            raise ValidationFailure("peer return coverage moves under truncation")
        worst_pr = max(worst_pr, float((a[both] - b[both]).abs().max()))
        a, b = full_news.iloc[i], sub_news.iloc[-1]
        both = a.notna() & b.notna()
        worst_news = max(worst_news, float((a[both] - b[both]).abs().max()))
        compared += int(both.sum())
    if worst_pr > 1e-12 or worst_news > 1e-12:
        raise ValidationFailure(
            f"look-ahead: peer gap {worst_pr:.2e}, news gap {worst_news:.2e}")
    return (f"peer gap {worst_pr:.1e}, news gap {worst_news:.1e} over "
            f"{n_dates} truncation dates, {compared:,} names")


def check_peer_sets(prices, pcfg, rng, n=12) -> str:
    rets = prices.close.pct_change(fill_method=None)
    refreshes = refresh_positions(len(rets), pcfg)
    checked = 0
    for _ in range(3):
        pos = refreshes[int(rng.integers(len(refreshes)))]
        peers = peers_at(rets, pos, pcfg)
        win = rets.iloc[pos - pcfg.corr_window + 1:pos + 1]
        usable = win.columns[win.notna().sum() >= pcfg.min_obs]
        for sym in rng.choice(sorted(peers), size=min(n, len(peers)),
                              replace=False):
            rho = win[usable].corrwith(win[sym], drop=False).drop(sym)
            expect = list(rho.sort_values(ascending=False,
                                          kind="stable").index[:pcfg.k])
            if set(expect) != set(peers[sym]):
                raise ValidationFailure(
                    f"peer set for {sym} on {rets.index[pos]:%Y-%m-%d}: "
                    f"{peers[sym][:5]}... vs brute force {expect[:5]}...")
            checked += 1
    return f"{checked} sampled peer sets match a brute-force correlation ranking"


# ==========================================================================
# Stage 1: information
# ==========================================================================

def partial_ic(term, base, fwd, mask):
    """IC of `term` after removing what the base score already ranks."""
    x = term.where(mask).rank(axis=1)
    y = base.where(mask).rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    beta = (x * y).sum(axis=1) / (y * y).sum(axis=1)
    resid = x - y.mul(beta, axis=0)
    return row_spearman(resid, fwd.where(mask))


def halves(ic: pd.Series, h: int):
    ic = ic.dropna()
    mid = ic.index[len(ic) // 2]
    a, b = ic_stats(ic.loc[:mid], h), ic_stats(ic.loc[mid:], h)
    return a, b, mid


def stage_ic(prices, scores, components, mask, horizons, close) -> pd.DataFrame:
    rows = []
    fwds = {h: forward_returns(prices, h, "open").reindex_like(scores["base"])
            for h in horizons}
    base = scores["base"]

    print("\n" + "=" * 104)
    print("STAGE 1 - INFORMATION.  Common mask: tradable, scored by EVERY arm.")
    print(f"  {mask.sum(axis=1).mean():.0f} names per date on average")
    print("=" * 104)

    print("\n  A. Mean IC of each full score  (* |t|>=2, overlap-corrected)")
    print(f"    {'score':<18}" + "".join(f"{str(h) + 'd':>12}" for h in horizons))
    ic_keep = {}
    for name, sc in scores.items():
        cells = ""
        for h in horizons:
            ic = row_spearman(sc.where(mask), fwds[h].where(mask))
            ic_keep[(name, h)] = ic
            st = ic_stats(ic, h)
            st.update({"Kind": "score", "Name": name})
            rows.append(st)
            cells += f"{st['Mean IC']:+.4f}{'*' if abs(st['t']) >= 2 else ' ':>1}".rjust(12)
        print(f"    {name:<18}{cells}")

    print("\n  B. Paired IC difference vs base, date by date: does the new score")
    print("     rank better on the SAME day?  Full sample, then each half.")
    print(f"    {'score':<18}{'h':>4}{'dIC':>9}{'t':>7}{'half 1':>10}{'t':>7}"
          f"{'half 2':>10}{'t':>7}")
    for name in scores:
        if name == "base":
            continue
        for h in horizons:
            d = (ic_keep[(name, h)] - ic_keep[("base", h)]).dropna()
            st = ic_stats(d, h)
            a, b, mid = halves(d, h)
            st.update({"Kind": "paired vs base", "Name": name,
                       "H1 mean": a["Mean IC"], "H1 t": a["t"],
                       "H2 mean": b["Mean IC"], "H2 t": b["t"],
                       "Split": mid})
            rows.append(st)
            print(f"    {name:<18}{h:>4}{st['Mean IC']:>+9.4f}{st['t']:>7.2f}"
                  f"{a['Mean IC']:>+10.4f}{a['t']:>7.2f}"
                  f"{b['Mean IC']:>+10.4f}{b['t']:>7.2f}")
    print(f"     halves split at {mid:%Y-%m-%d}")

    print("\n  C. Partial IC of each component, CONDITIONAL on the base score")
    print("     (signed the way the hypothesis predicts: positive = as predicted)")
    print(f"    {'component':<36}{'h':>4}{'pIC':>9}{'t':>7}{'half 1':>10}{'t':>7}"
          f"{'half 2':>10}{'t':>7}")
    for name, term in components.items():
        for h in horizons:
            ic = partial_ic(term.reindex_like(base), base, fwds[h], mask)
            st = ic_stats(ic, h)
            a, b, mid = halves(ic, h)
            st.update({"Kind": "partial vs base", "Name": name,
                       "H1 mean": a["Mean IC"], "H1 t": a["t"],
                       "H2 mean": b["Mean IC"], "H2 t": b["t"]})
            rows.append(st)
            print(f"    {name:<36}{h:>4}{st['Mean IC']:>+9.4f}{st['t']:>7.2f}"
                  f"{a['Mean IC']:>+10.4f}{a['t']:>7.2f}"
                  f"{b['Mean IC']:>+10.4f}{b['t']:>7.2f}")

    # Survivorship: drop names we know ex-post were the biggest winners.
    print("\n  D. SURVIVORSHIP BOUND on the paired difference vs base, 42d.")
    print("     Ex-post biggest winners removed; a collapse means hindsight.")
    full_ret = close.ffill().iloc[-1] / close.bfill().iloc[0] - 1
    h = 42 if 42 in horizons else horizons[0]
    for arm in ("P3 resid", "N1 news"):
        for pct in (0.0, 0.10, 0.20):
            m = mask.copy()
            if pct:
                drop = set(full_ret[full_ret >= full_ret.quantile(1 - pct)].index)
                m[[c for c in m.columns if c in drop]] = False
            d = (row_spearman(scores[arm].where(m), fwds[h].where(m))
                 - row_spearman(base.where(m), fwds[h].where(m))).dropna()
            st = ic_stats(d, h)
            print(f"    {arm:<10} ex top {pct:>4.0%} winners   dIC "
                  f"{st['Mean IC']:+.4f}  t {st['t']:+.2f}")
            st.update({"Kind": f"survivorship ex {pct:.0%}", "Name": arm})
            rows.append(st)

    # What a news-gap pullback looks like going forward, by itself: the mean
    # 42d forward return of names with and without a news gap, among the
    # top decile of the base score (the region Track J actually buys from).
    print("\n  E. Inside base's top decile: forward return with vs without a news gap")
    top = base.where(mask).rank(axis=1, pct=True) >= 0.9
    size = -components["-news (gap on volume)"].reindex_like(base)
    f = fwds[h].where(mask)
    # Descriptive only, not an arm: the pre-registered N1 uses the continuous
    # size.  Any gap at all fires on most names, because a 63-day window nearly
    # always holds an earnings date; the 3-sigma split asks about LARGE shocks.
    for lab, sel in (("gap >= 3 sd", top & (size >= 3)),
                     ("gap 0-3 sd", top & (size > 0) & (size < 3)),
                     ("no gap", top & (size == 0))):
        per_date = f.where(sel).mean(axis=1).dropna().iloc[::h]
        share = (sel.sum(axis=1) / top.sum(axis=1).replace(0, np.nan)).mean()
        print(f"    {lab:<12} {per_date.mean():+.2%} per {h}d   "
              f"({share:.0%} of top-decile names, {len(per_date)} periods)")

    return pd.DataFrame(rows)


# ==========================================================================
# Stage 2: portfolio
# ==========================================================================

def phase_calendars(sessions, weekdays, anchor, anchor_weeks):
    out = []
    for wd in weekdays:
        for w in range(anchor_weeks):
            a = pd.Timestamp(anchor) + pd.Timedelta(weeks=w)
            out.append(((wd, w), rotation_dates(sessions, weekday=wd,
                                                every_weeks=2, anchor=a)))
    return out


def window_returns(r: pd.Series) -> pd.Series:
    g = r.groupby([r.index.year, (r.index.month - 1) // 6])
    cnt = g.size()
    out = (1 + r).groupby([r.index.year, (r.index.month - 1) // 6]).prod() - 1
    return out[cnt >= 100]


def main() -> int:
    p = argparse.ArgumentParser(description="Track J: why did it pull back?")
    p.add_argument("--stage", choices=["ic", "portfolio", "both"], default="both")
    p.add_argument("--as-of", default="2026-11-24",
                   help="the session the live CSV was written for")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--min-adv", type=float, default=10e6)
    p.add_argument("--min-price", type=float, default=5.0)
    p.add_argument("--account", type=float, default=100_000.0)
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--hold", type=int, default=40)
    p.add_argument("--tranches", type=int, default=4)
    p.add_argument("--anchor", default="2026-09-15")
    p.add_argument("--phases", type=int, default=10,
                   help="rotation phases (weekday x anchor week), live first")
    p.add_argument("--horizons", type=int, nargs="+", default=[21, 42, 63])
    p.add_argument("--caps", type=int, nargs="+", default=[2, 3])
    p.add_argument("--cap-only", action="store_true",
                   help="stage 2 runs base and the cap sweep only (0e shape check)")
    p.add_argument("--out-suffix", default="",
                   help="appended to stage-2 export names, so a sweep does not "
                        "overwrite the main run")
    # PeerConfig
    p.add_argument("--corr-window", type=int, default=252)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--refresh", type=int, default=21)
    p.add_argument("--min-obs", type=int, default=200)
    p.add_argument("--vol-mult", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    rcfg = ReversalConfig()
    pcfg = PeerConfig(corr_window=args.corr_window, k=args.k,
                      refresh=args.refresh, min_obs=args.min_obs,
                      pullback_window=rcfg.short_window,
                      news_window=rcfg.short_window, vol_mult=args.vol_mult)
    cfg = build_config(args.top_n, args.hold, sector_cap=0)  # the study adds its own cap
    lcfg = LiquidityConfig(account_notional=args.account)
    rng = np.random.default_rng(args.seed)

    print("=" * 104)
    print("TRACK J - WHY DID IT PULL BACK?  TODO 0n #3 (peers), #1 (news), 0e (cap)")
    print(f"Started {datetime.now():%Y-%m-%d %H:%M:%S}   as-of {args.as_of}")
    print(f"peers: k={pcfg.k}, {pcfg.corr_window}d correlation, refresh every "
          f"{pcfg.refresh}d   news: gap on >= {pcfg.vol_mult}x volume")
    print("=" * 104)

    prices, volume, defensive = load_live_panel(args)
    close = prices.close
    print(f"  panel {close.shape[1]} names, {close.index[0]:%Y-%m-%d}.."
          f"{close.index[-1]:%Y-%m-%d}")
    tmask = tradable_mask(close, volume, args.min_adv, args.min_price, lcfg)
    ranking, _base_unused, _ = compute_scores(prices, cfg)

    scores_raw, components, parts, pr, news, resid_score, base_raw = \
        build_scores(prices, volume, rcfg, pcfg, ranking)
    scored = {k: apply_tradable(v, tmask, defensive) for k, v in scores_raw.items()}

    sectors = dict(pd.read_csv(REPO_ROOT / "sector_cache.csv")
                   .dropna().itertuples(index=False, name=None))
    # Industry labels, descriptive only (the semis share); the store the live
    # runner maintains.  The 2026-11-30 study read the same fetch.
    from momentum.sectors import industry_map, load_labels
    industries = industry_map(load_labels())
    print(f"  sectors for {sum(c in sectors for c in close.columns)} names; "
          f"industries for {sum(c in industries for c in close.columns)}")

    slip = slippage_panel(close, volume, lcfg, top_n=cfg.top_n * args.tranches)
    corr = RollingCorrelation(close, cfg.correlation.window)
    calendars = phase_calendars(close.index, [TUESDAY, 0, 2, 3, 4],
                                args.anchor, 2)
    # Live phase first: Tuesday, anchor week 0.
    calendars = calendars[:args.phases]

    # ---------------- validation ----------------
    print("\n" + "=" * 104)
    print("VALIDATION - nothing below is printed unless all of these pass")
    print("=" * 104)
    try:
        live_rot = calendars[0][1]
        t0 = time.time()
        b0 = make_builder(scored["base"], prices, cfg, corr)
        comb0, _, _ = simulate_calendar(b0, scored["base"], prices, cfg,
                                        live_rot, args.tranches, slip)
        print(f"  PASS  1  base arm reproduces the live Track J series\n"
              f"           {check_live_reconciliation(comb0)}"
              f"   ({time.time() - t0:.0f}s per arm-phase)")
        print(f"  PASS  2  P3 with zero peer return == live score\n"
              f"           {check_zero_peer_identity(resid_score, prices, pcfg, base_raw)}")
        print(f"  PASS  3  sector-cap walk, non-binding, == production\n"
              f"           {check_cap_parity(scored['base'], prices, cfg, corr, live_rot, sectors)}")
        print(f"  PASS  4  no look-ahead under truncation\n"
              f"           {check_truncation(prices, volume, pcfg, rng)}")
        print(f"  PASS  5  peer sets vs brute force\n"
              f"           {check_peer_sets(prices, pcfg, rng)}")
    except ValidationFailure as exc:
        print("\n  VALIDATION FAILED - refusing to report\n  " + str(exc))
        return 3

    cov = (scored["P3 resid"].notna().sum(axis=1)
           / scored["base"].notna().sum(axis=1).replace(0, np.nan))
    print(f"\n  P3 scores {cov.loc[cov.notna()].iloc[300:].mean():.1%} of the "
          f"names base scores (peer set needs {pcfg.min_obs} returns at the "
          f"last refresh)")

    # ---------------- stage 1 ----------------
    if args.stage in ("ic", "both"):
        mask = scored["base"].notna()
        for v in scored.values():
            mask = mask & v.notna()
        for sym in defensive:
            if sym in mask.columns:
                mask[sym] = False
        ic = stage_ic(prices, scored, components, mask, args.horizons, close)
        ic.to_csv(REPO_ROOT / OUT_IC, index=False)
        n_tests = len(ic[ic["Kind"].isin(["paired vs base", "partial vs base"])])
        print(f"\n  MULTIPLICITY.  {n_tests} paired/partial cells above; at "
              f"alpha=0.05 about {0.05 * n_tests:.1f} clear |t|>=2 by chance.\n"
              f"  Horizons overlap and arms share terms, so they are not "
              f"independent; read halves first.")

    if args.stage == "ic":
        return 0

    # ---------------- stage 2 ----------------
    if args.cap_only:
        # The 0e shape check: base and a sweep of caps, nothing else.
        arms = [("base", "base", None)]
    else:
        arms = [(name, name, None) for name in scored]
    arms += [(f"base cap{c}", "base", c) for c in args.caps]
    if not args.cap_only and 3 in args.caps:
        arms += [("P3 cap3", "P3 resid", 3)]

    print("\n" + "=" * 104)
    print(f"STAGE 2 - PORTFOLIO.  Live configuration, {len(calendars)} rotation "
          f"phases, {len(arms)} arms.")
    print("=" * 104, flush=True)

    def sfx(name: str) -> str:
        stem, ext = name.rsplit(".", 1)
        return f"{stem}{args.out_suffix}.{ext}"

    rows, comp_rows, win_rows = [], [], []
    base_windows = {}
    for (wd, w), rot in calendars:
        for arm, score_key, cap in arms:
            t0 = time.time()
            b = make_builder(scored[score_key], prices, cfg, corr,
                             sectors, cap)
            r, turn, picks = simulate_calendar(b, scored[score_key], prices,
                                               cfg, rot, args.tranches, slip)
            m = calculate_performance_metrics(
                r, risk_free_rate=cfg.execution.risk_free_rate)
            c = composition(picks, sectors, industries)
            rows.append({"Arm": arm, "Weekday": wd, "AnchorWeek": w,
                         "CAGR": m["cagr"], "Sharpe": m["sharpe_ratio"],
                         "MaxDD": m["max_drawdown"], "Calmar": m["calmar_ratio"],
                         "Volatility": m["volatility"], "Turnover": turn, **c})
            wr = window_returns(r)
            if arm == "base":
                base_windows[(wd, w)] = wr
            else:
                d = (wr - base_windows[(wd, w)]).dropna()
                for k_, v in d.items():
                    win_rows.append({"Arm": arm, "Weekday": wd,
                                     "AnchorWeek": w, "Window": f"{k_[0]}H{k_[1] + 1}",
                                     "Excess": v})
            print(f"  phase wd{wd} w{w}  {arm:<14} CAGR {m['cagr']:7.2%}  "
                  f"Sharpe {m['sharpe_ratio']:5.2f}  DD {m['max_drawdown']:7.1%}  "
                  f"book max-sector {c['book max-sector share']:.0%}  "
                  f"semis {c['book semis share']:.1%}  ({time.time() - t0:.0f}s)",
                  flush=True)

    ph = pd.DataFrame(rows)
    ph.to_csv(REPO_ROOT / sfx(OUT_PHASES), index=False)
    wins = pd.DataFrame(win_rows)
    wins.to_csv(REPO_ROOT / sfx(OUT_WINDOWS), index=False)

    # ---------------- summary ----------------
    print("\n" + "=" * 104)
    print("SUMMARY - medians across phases; paired against base phase by phase")
    print("=" * 104)
    base_ph = ph[ph["Arm"] == "base"].set_index(["Weekday", "AnchorWeek"])
    print(f"\n  {'arm':<14}{'CAGR':>8}{'dCAGR':>8}{'won':>6}{'Sharpe':>8}"
          f"{'dShrp':>7}{'MaxDD':>8}{'Vol':>7}{'turn':>7}   "
          f"{'6m win':>7}{'6m med':>8}")
    summ = []
    for arm, _, _ in arms:
        a = ph[ph["Arm"] == arm].set_index(["Weekday", "AnchorWeek"])
        dc = a["CAGR"] - base_ph["CAGR"].reindex(a.index)
        ds = a["Sharpe"] - base_ph["Sharpe"].reindex(a.index)
        wsub = wins[wins["Arm"] == arm]["Excess"] if len(wins) else pd.Series(dtype=float)
        row = {"Arm": arm, "CAGR": a["CAGR"].median(), "dCAGR": dc.median(),
               "Won": int((dc > 0).sum()), "Phases": len(a),
               "Sharpe": a["Sharpe"].median(), "dSharpe": ds.median(),
               "MaxDD": a["MaxDD"].median(), "Vol": a["Volatility"].median(),
               "Turnover": a["Turnover"].median(),
               "6m win": float((wsub > 0).mean()) if len(wsub) else np.nan,
               "6m median": float(wsub.median()) if len(wsub) else np.nan}
        summ.append(row)
        print(f"  {arm:<14}{row['CAGR']:>8.2%}{row['dCAGR']:>+8.2%}"
              f"{row['Won']:>3}/{row['Phases']:<2}{row['Sharpe']:>8.2f}"
              f"{row['dSharpe']:>+7.2f}{row['MaxDD']:>8.1%}{row['Vol']:>7.1%}"
              f"{row['Turnover']:>7.0%}   "
              + (f"{row['6m win']:>7.0%}{row['6m median']:>+8.2%}"
                 if arm != "base" else f"{'':>7}{'':>8}"))

    print("\n  COMPOSITION (medians across phases)")
    cols = ["sleeve max-sector share", "sleeves >=50% one sector",
            "book max-sector share", "book effective sectors",
            "book Technology share", "book semis share", "book semis worst"]
    short = ["sleeve max", "sl>=50%", "book max", "eff sec", "Tech", "semis",
             "semis wst"]
    print(f"  {'arm':<14}" + "".join(f"{s:>10}" for s in short))
    comp = ph.groupby("Arm")[cols].median()
    for arm, _, _ in arms:
        r = comp.loc[arm]
        print(f"  {arm:<14}" + "".join(
            f"{r[c]:>10.2f}" if c == "book effective sectors" else f"{r[c]:>10.1%}"
            for c in cols))
    comp.to_csv(REPO_ROOT / sfx(OUT_SECTORS))

    print("\n  READ IT THIS WAY.  An arm is a candidate only if it wins CAGR in")
    print("  most phases with Sharpe no worse, and Stage 1 shows the gain in")
    print("  both halves.  Composition is the reason this was asked; a cap that")
    print("  diversifies at no cost to CAGR is a result even if no score wins.")
    print(f"\n  Exports: {OUT_IC}, {sfx(OUT_PHASES)}, {sfx(OUT_WINDOWS)}, "
          f"{sfx(OUT_SECTORS)}")
    print(f"Completed {datetime.now():%Y-%m-%d %H:%M:%S}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
