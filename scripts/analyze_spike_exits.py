"""
Sell on positive surprise?  A held name spikes; does it give the spike back?

Asked 2026-12-09 (James), prompted by SLS: +156% on 2026-11-17 on news, then
-33% over the six sessions to the 11-25 sale, then +38% again by 12-03.  Track
J keeps names that fall (they tend to rebound; TODO 0g: holding wins); the
question is the mirror image: should a name that jumps be sold, to lock in a
gain that will likely retreat?

THE BASELINE HAD TO CHANGE FIRST (stage 0)

`simulate_portfolio` resets every name to equal weight every day, at no cost
(`_segment_return`'s docstring calls it a known approximation).  In that
world a spike is trimmed back to slot size the next morning for free, so
"trim the windfall" cannot be tested against it, and the account, which lets
weights drift until a trade touches them, is not what it describes.  This
script simulates the same picks buy-and-hold (weights drift between
rotations) and reports the gap; every spike rule is measured against the
buy-and-hold book.

THE RULES (fixed before the run, with James)

  trigger   vol-scaled: the day's move net of beta x SPY, in the name's own
            residual sigma, both from a 126-day window ending the day BEFORE
            (analyze_outsized.py's yardstick, with beta lagged too) - 3, 4, 5
            sigma; or a fixed day's return - +15%, +20%, +30%.  Upside only.
  action    at the next open: trim back to slot size (1/8 of the sleeve), or
            sell the whole position.
  proceeds  cash until the sleeve rotates; spread pro-rata over the sleeve's
            other names; an off-cycle rebalance of the sleeve to equal
            weights; or (sell-all only) the highest-ranked name not held.
  costs     per-name slippage at the fill date, on every weight that moves.

STAGES

  1  event study: forward return from the next open after a spike, against
     every other name-day, over the whole tradable pool and over held days;
     split by overnight gap vs intraday (the earnings/news proxy) and halves.
  2  portfolio: 10 rotation phases x every rule, against buy-and-hold.
     Bar (James): CAGR up in >= 8/10 phases, Sharpe no worse, a ridge across
     thresholds not one lucky setting - and enough to pay for watching the
     book between rotations.

VALIDATION (nothing is reported unless all pass)

  1  simulate_portfolio on the live calendar reproduces the live CSV.
  2  this engine with a daily reset reproduces simulate_portfolio, per sleeve.
  3  a rule that never fires reproduces the buy-and-hold engine exactly.
  4  the trigger is causal: z on a date is unchanged when the panel is cut there.

Survivorship cuts toward selling: names that spiked and then collapsed into
delisting are absent from a pool of today's survivors, so the reversal case is
understated, not overstated.

Run:  python scripts/analyze_spike_exits.py            (about 15 minutes)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum import sectors as seclab
from momentum.backtest import _PortfolioBuilder, simulate_portfolio
from momentum.liquidity import (LiquidityConfig, apply_tradable,
                                slippage_panel, tradable_mask)
from momentum.metrics import calculate_performance_metrics
from momentum.reversal import ReversalConfig, build_terms, composite
from momentum.schedule import TUESDAY, sleeve_assignment
from momentum.strategy import compute_scores

from scripts.analyze_peer_pullback import (load_live_panel, phase_calendars,
                                           window_returns)
from scripts.run_live_trackj import build_config

LIVE_PERF = "trackj_portfolio_performance.csv"
OUT_EVENTS = "trackj_spike_events.csv"
OUT_PHASES = "trackj_spike_phases.csv"
SPLIT = pd.Timestamp("2018-10-01")      # the halves used across FINDINGS
RECENT = pd.Timestamp("2021-01-01")     # James: the news cycle changed in the last several years


class ValidationFailure(RuntimeError):
    pass


# ==========================================================================
# The trigger
# ==========================================================================

def spike_z(close: pd.DataFrame, spy: pd.Series, window: int) -> pd.DataFrame:
    """Residual move in the name's own sigma, from a window ending the day before."""
    r = close.pct_change()
    m = spy.reindex(close.index).pct_change()
    beta = r.rolling(window).cov(m).div(m.rolling(window).var(), axis=0).shift(1)
    resid = r.sub(beta.mul(m, axis=0))
    sigma = resid.rolling(window).std().shift(1)
    return resid.div(sigma)


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str            # "z" or "ret"
    level: float
    size: str            # "trim" or "all"
    dest: str            # "cash", "spread", "rebal", "next"


def rules() -> List[Rule]:
    out = []
    for kind, levels in (("z", (3.0, 4.0, 5.0)), ("ret", (0.15, 0.20, 0.30))):
        for lv in levels:
            tag = f"{lv:.0f}sd" if kind == "z" else f"+{lv:.0%}"
            for size, dests in (("trim", ("cash", "spread", "rebal")),
                                ("all", ("cash", "spread", "rebal", "next"))):
                for dest in dests:
                    out.append(Rule(f"{tag} {size}>{dest}", kind, lv, size, dest))
    return out


# ==========================================================================
# The engine: one sleeve, buy-and-hold or daily reset, optional spike rule
# ==========================================================================

class Panel:
    """Numpy views of everything the engine reads, built once."""

    def __init__(self, prices, slip, z, scored):
        self.dates = prices.close.index
        self.syms = list(prices.close.columns)
        self.col = {s: i for i, s in enumerate(self.syms)}
        self.C = prices.close.to_numpy(float)
        self.O = prices.open_.reindex_like(prices.close).to_numpy(float)
        self.R = slip.reindex_like(prices.close).to_numpy(float)
        self.Z = z.reindex_like(prices.close).to_numpy(float)
        with np.errstate(all="ignore"):
            self.RET = self.C / np.vstack([np.full(self.C.shape[1], np.nan), self.C[:-1]]) - 1
        self.scored = scored


def _leg(w: Dict[int, float], p0: np.ndarray, p1: np.ndarray):
    """Return over one leg, renormalized over names with usable prices (as
    `_segment_return_weighted`), and each name's growth factor."""
    usable, num, grow = 0.0, 0.0, {}
    for j, wj in w.items():
        a, b = p0[j], p1[j]
        if np.isfinite(a) and np.isfinite(b) and a != 0:
            g = b / a - 1
            usable += wj
            num += wj * g
            grow[j] = g
        else:
            grow[j] = 0.0
    unpriced = sum(w.values()) - usable
    if usable <= 0:
        return 0.0, grow
    # Cash earns nothing; a name without a price is left out and the rest
    # renormalized - with no cash this is exactly simulate_portfolio's rule.
    return num / (1.0 - unpriced), grow


def _cost(old: Dict[int, float], new: Dict[int, float], rates: np.ndarray, flat: float) -> float:
    c = 0.0
    for j in set(old) | set(new):
        d = abs(new.get(j, 0.0) - old.get(j, 0.0))
        if d:
            r = rates[j]
            c += d * (r if np.isfinite(r) else flat)
    return c


def _grow(w: Dict[int, float], cash: float, grow: Dict[int, float], r: float):
    """Weights after a leg.  Normalized so positions + cash = 1: a name with no
    price held flat would otherwise let the book gain or lose value from nothing."""
    new = {j: wj * (1 + grow[j]) for j, wj in w.items()}
    total = sum(new.values()) + cash
    if total <= 0:
        return {j: 0.0 for j in w}, 0.0
    return {j: v / total for j, v in new.items()}, cash / total


def run_sleeve(P: Panel, picks: Dict[pd.Timestamp, List[str]], flat: float,
               mode: str = "drift", rule: Optional[Rule] = None, n_slots: int = 8):
    """Daily net returns for one sleeve.  mode 'reset' = simulate_portfolio's
    daily equal-weight reset; 'drift' = buy-and-hold between rotations."""
    dates = P.dates
    tgt = pd.Series({d: picks[d] for d in sorted(picks)}, dtype=object)
    tgt = tgt.reindex(dates).ffill()
    held: List[str] = []
    w: Dict[int, float] = {}
    cash = 0.0
    pending: List[int] = []
    out_d, out_r, actions = [], [], 0
    for i in range(1, len(dates)):
        sig = tgt.iloc[i - 1]
        if not isinstance(sig, list):
            continue
        cp, op, cn = P.C[i - 1], P.O[i], P.C[i]
        cost = 0.0
        if sig != held:
            new = {P.col[s]: 1.0 / len(sig) for s in sig}
            if held and mode == "reset":
                # simulate_portfolio: the old book at equal weight, and the
                # cost charged on those weights
                w, cash = {P.col[s]: 1.0 / len(held) for s in held}, 0.0
                old = dict(w)
                r1, _ = _leg(w, cp, op)
            elif held:
                r1, g = _leg(w, cp, op)
                w, cash = _grow(w, cash, g, r1)
                old = dict(w)                  # what is actually held at the open
            else:
                old = {}
            r2, g2 = _leg(new, op, cn)
            gross = (1 + r1) * (1 + r2) - 1 if held else r2
            cost = _cost(old, new, P.R[i], flat)
            held, cash, pending = list(sig), 0.0, []
            w, cash = _grow(new, 0.0, g2, r2)
        elif not held:
            continue
        else:
            if mode == "reset":
                w, cash = {P.col[s]: 1.0 / len(held) for s in held}, 0.0
            if pending:
                r1, g = _leg(w, cp, op)
                w, cash = _grow(w, cash, g, r1)
                before = dict(w)
                w, cash = act(P, w, cash, pending, rule, i - 1, held, n_slots)
                cost = _cost(before, w, P.R[i], flat)
                actions += len(pending)
                pending = []
                r2, g2 = _leg(w, op, cn)
                gross = (1 + r1) * (1 + r2) - 1
                w, cash = _grow(w, cash, g2, r2)
            else:
                gross, g = _leg(w, cp, cn)
                w, cash = _grow(w, cash, g, gross)
        out_d.append(dates[i])
        out_r.append(gross - cost)
        # detect at this close; act at the next open unless the sleeve rotates then
        if rule is not None and i + 1 < len(dates):
            nxt = tgt.iloc[i]
            if isinstance(nxt, list) and nxt == held:
                src = P.Z if rule.kind == "z" else P.RET
                pending = [j for j in w if w[j] > 0 and np.isfinite(src[i, j]) and src[i, j] >= rule.level]
    return pd.Series(out_r, index=pd.DatetimeIndex(out_d)), actions


def act(P: Panel, w: Dict[int, float], cash: float, flagged: List[int], rule: Rule,
        i_signal: int, held: List[str], n_slots: int):
    """Apply a spike rule at the open.  Weights are fractions of the sleeve."""
    w = dict(w)
    slot = 1.0 / n_slots
    for j in flagged:
        x = w.get(j, 0.0) - slot if rule.size == "trim" else w.get(j, 0.0)
        if x <= 1e-12:
            continue
        w[j] -= x
        if w[j] <= 1e-12:
            del w[j]
        others = [k for k in w if k != j]
        if rule.dest == "cash" or not others and rule.dest != "next":
            cash += x
        elif rule.dest == "spread":
            tot = sum(w[k] for k in others)
            for k in others:
                w[k] += x * w[k] / tot if tot > 0 else x / len(others)
        elif rule.dest == "rebal":
            names = list(w)
            total = sum(w.values()) + x
            w = {k: total / len(names) for k in names}
        elif rule.dest == "next":
            row = P.scored.loc[P.dates[i_signal]].dropna().sort_values(ascending=False)
            taken = set(w)
            pick = next((P.col[s] for s in row.index if P.col.get(s) is not None
                         and P.col[s] not in taken), None)
            if pick is None:
                cash += x
            else:
                w[pick] = w.get(pick, 0.0) + x
    return w, cash


def run_book(P, picks_by_sleeve, flat, mode="drift", rule=None):
    rets, acts = [], 0
    for j, picks in picks_by_sleeve.items():
        r, a = run_sleeve(P, picks, flat, mode, rule)
        rets.append(r.rename(f"s{j}"))
        acts += a
    return pd.concat(rets, axis=1).mean(axis=1).dropna(), acts


# ==========================================================================
# Stage 1: the event study
# ==========================================================================

def event_study(prices, z, tmask, defensive, horizons, held_mask=None) -> pd.DataFrame:
    """Return from the next open to the close h sessions on, minus the same
    return averaged over every tradable name that day (the market and the
    day's mood both drop out), for spike name-days against all name-days."""
    C, O = prices.close, prices.open_.reindex_like(prices.close)
    r = C.pct_change()
    gap = O / C.shift(1) - 1
    ok = tmask.copy()
    for s in defensive:
        if s in ok.columns:
            ok[s] = False
    universe = ok.copy()
    if held_mask is not None:
        ok = ok & held_mask.reindex_like(ok).fillna(False).astype(bool)
    rows = []
    periods = [("both", lambda d: d == d), ("H1", lambda d: d < SPLIT),
               ("H2", lambda d: d >= SPLIT), ("2021+", lambda d: d >= RECENT)]
    # James (2026-12-09): the news cycle is now fast enough that over/under-
    # shoots correct within hours.  If so, the giveback sits in the overnight
    # after the spike, before a next-open sale can act, and selling at the
    # spike-day close beats the next open - more so lately.  So: both entry
    # points, the overnight leg on its own, and a 2021+ period.
    entries = {"next open": (O.shift(-1), horizons),
               "spike close": (C, horizons),
               "overnight": (C, [0])}
    for ename, (entry, hs) in entries.items():
        for h in hs:
            if ename == "overnight":
                fwd = O.shift(-1) / C - 1            # spike close -> next open
            else:
                fwd = C.shift(-h) / entry - 1
            exc = fwd.sub(fwd.where(universe).mean(axis=1), axis=0)
            base = exc.where(ok).stack().dropna()      # pandas 3: stack keeps NaN
            bdates = base.index.get_level_values(0)
            for label, trig in [("z>=3", z >= 3), ("z>=4", z >= 4), ("z>=5", z >= 5),
                                ("ret>=15%", r >= 0.15), ("ret>=20%", r >= 0.20),
                                ("ret>=30%", r >= 0.30)]:
                ev = (trig & ok)
                gapshare = (gap / r).where(ev)
                for split, m in [("all", ev), ("gap-led", ev & (gapshare >= 0.5)),
                                 ("intraday-led", ev & (gapshare < 0.5))]:
                    x = exc.where(m).stack().dropna()
                    xdates = x.index.get_level_values(0)
                    for per, f in periods:
                        xs, bs = x[f(xdates)], base[f(bdates)]
                        if len(xs) < 5:
                            continue
                        rows.append({"entry": ename, "h": h, "trigger": label, "split": split,
                                     "half": per, "n": len(xs), "mean": xs.mean(),
                                     "median": xs.median(), "hit": (xs > 0).mean(),
                                     "base_mean": bs.mean(), "diff": xs.mean() - bs.mean(),
                                     "t": (xs.mean() - bs.mean()) / (xs.std(ddof=1) / np.sqrt(len(xs)))})
    return pd.DataFrame(rows)


# ==========================================================================
# main
# ==========================================================================

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--as-of", default="2026-12-08",
                   help="the session the live CSV was written for")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--min-adv", type=float, default=10e6)
    p.add_argument("--min-price", type=float, default=5.0)
    p.add_argument("--account", type=float, default=100_000.0)
    p.add_argument("--anchor", default="2026-09-15")
    p.add_argument("--phases", type=int, default=10)
    p.add_argument("--window", type=int, default=126, help="beta / sigma window")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10, 21])
    p.add_argument("--stage", choices=["events", "portfolio", "both"], default="both")
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    cfg = build_config(8, 40)
    rcfg = ReversalConfig()
    lcfg = LiquidityConfig(account_notional=args.account)
    tranches = 4

    print("=" * 104)
    print("TRACK J - SELL ON POSITIVE SURPRISE?   (James, 2026-12-09; prompted by SLS 2026-11-17)")
    print(f"Started {datetime.now():%Y-%m-%d %H:%M:%S}   as-of {args.as_of}   "
          f"trigger window {args.window}d")
    print("=" * 104, flush=True)

    prices, volume, defensive = load_live_panel(args)
    close = prices.close
    tmask = tradable_mask(close, volume, args.min_adv, args.min_price, lcfg)
    ranking, _b, _ = compute_scores(prices, cfg)
    terms = build_terms(close, rcfg)
    pull = composite(terms, replace(rcfg, turn_weight=-1.0, strength_weight=0.0,
                                    room_weight=1.0), "flip").reindex_like(ranking)
    scored = apply_tradable(pull, tmask, defensive)
    sectors = seclab.sector_map(seclab.effective_labels())
    slip = slippage_panel(close, volume, lcfg, top_n=cfg.top_n * tranches)
    z = spike_z(close, prices.spy, args.window)
    P = Panel(prices, slip, z, scored)
    flat = cfg.execution.slippage_frac
    print(f"  panel {close.shape[1]} names, {close.index[0]:%Y-%m-%d}..{close.index[-1]:%Y-%m-%d}",
          flush=True)

    builder = _PortfolioBuilder(
        scored, price_columns=list(close.columns), top_n=cfg.top_n,
        min_data_days=cfg.min_data_days, hold_days=cfg.hold_days,
        vix_data=prices.vix, vix_config=cfg.vix, base_composite_scores=None,
        velocity_config=cfg.velocity,
        correlation_config=replace(cfg.correlation, sector_cap_from=None),
        graduated_config=cfg.graduated_vix, exit_config=None, close=close,
        rank_offset=cfg.rank_offset, rank_offset_scope=cfg.rank_offset_scope,
        monitor_symbols=cfg.monitor_symbols, sector_labels=sectors)

    def picks_for(rot):
        assign = sleeve_assignment(rot, tranches)
        out = {}
        for j in range(tranches):
            pk = {}
            for d in [d for d in rot if assign[d] == j]:
                rec = builder.select_on(d)
                if rec:
                    pk[d] = list(rec["Selected_Stocks"])
            if pk:
                out[j] = pk
        return out

    calendars = phase_calendars(close.index, [TUESDAY, 0, 2, 3, 4], args.anchor, 2)[:args.phases]

    # ---------------- validation ----------------
    print("\n" + "=" * 104)
    print("VALIDATION - nothing below is printed unless all of these pass")
    print("=" * 104, flush=True)
    try:
        t0 = time.time()
        live = picks_for(calendars[0][1])
        sp, legacy = [], {}
        for j, pk in live.items():
            tgt = pd.Series({d: pk[d] for d in sorted(pk)}, dtype=object)
            tgt = tgt.reindex(close.index).ffill().dropna()
            r = simulate_portfolio(tgt, close, prices.open_, execution=cfg.execution,
                                   sizing=cfg.sizing, scores=scored, slippage_by_symbol=slip)
            legacy[j] = r.returns
            sp.append(r.returns.rename(f"s{j}"))
        comb = pd.concat(sp, axis=1).mean(axis=1).dropna()
        ref = pd.read_csv(REPO_ROOT / LIVE_PERF, index_col=0, parse_dates=True)["Portfolio_Return"]
        common = comb.index.intersection(ref.index)
        gap1 = float((comb.loc[common] - ref.loc[common]).abs().max())
        if gap1 > 1e-10 or len(common) < len(ref) - 1:
            raise ValidationFailure(f"live series: max gap {gap1:.2e} over {len(common)}/{len(ref)} days")
        print(f"  PASS  1  simulate_portfolio reproduces {LIVE_PERF}: max gap {gap1:.1e} "
              f"over {len(common)} days ({time.time() - t0:.0f}s)")

        gap2 = 0.0
        for j, pk in live.items():
            mine, _ = run_sleeve(P, pk, flat, "reset")
            c2 = mine.index.intersection(legacy[j].index)
            gap2 = max(gap2, float((mine.loc[c2] - legacy[j].loc[c2]).abs().max()))
            if len(c2) != len(legacy[j]):
                raise ValidationFailure(f"sleeve {j}: {len(c2)} vs {len(legacy[j])} days")
        if gap2 > 1e-10:
            raise ValidationFailure(f"engine in reset mode vs simulate_portfolio: {gap2:.2e}")
        print(f"  PASS  2  this engine, daily reset, reproduces simulate_portfolio per sleeve: "
              f"max gap {gap2:.1e}")

        drift, _ = run_book(P, live, flat, "drift")
        never, n_act = run_book(P, live, flat, "drift", Rule("never", "z", np.inf, "all", "cash"))
        gap3 = float((drift - never).abs().max())
        if gap3 != 0.0 or n_act:
            raise ValidationFailure(f"never-firing rule moved the book: {gap3:.2e}, {n_act} actions")
        print(f"  PASS  3  a rule that never fires == buy-and-hold, exactly")

        rng = np.random.default_rng(20261209)
        cut_dates = rng.choice(close.index[400:-5], 3, replace=False)
        for d in cut_dates:
            zc = spike_z(close.loc[:d], prices.spy.loc[:d], args.window).loc[d]
            zf = z.loc[d]
            both = zc.notna() & zf.notna()
            if not np.allclose(zc[both], zf[both], atol=1e-12) or (zc.notna() != zf.notna()).any():
                raise ValidationFailure(f"trigger changes when the panel is cut at {d:%Y-%m-%d}")
        print(f"  PASS  4  the trigger is causal (cut at 3 random dates)")
    except ValidationFailure as exc:
        print("\n  VALIDATION FAILED - refusing to report\n  " + str(exc))
        return 3

    # ---------------- stage 0 ----------------
    m_reset = calculate_performance_metrics(comb, risk_free_rate=cfg.execution.risk_free_rate)
    m_drift = calculate_performance_metrics(drift, risk_free_rate=cfg.execution.risk_free_rate)
    print("\n" + "=" * 104)
    print("STAGE 0 - THE SAME PICKS, DAILY RESET (the model's chart) vs BUY-AND-HOLD (the account)")
    print("=" * 104)
    for lab, m in (("daily reset", m_reset), ("buy-and-hold", m_drift)):
        print(f"  {lab:<14} CAGR {m['cagr']:7.2%}  Sharpe {m['sharpe_ratio']:5.2f}  "
              f"MaxDD {m['max_drawdown']:7.1%}  vol {m['volatility']:6.1%}")
    print(f"  difference     {m_reset['cagr'] - m_drift['cagr']:+.2%} CAGR a year, on the live phase",
          flush=True)

    # ---------------- stage 1 ----------------
    if args.stage in ("events", "both"):
        print("\n" + "=" * 104)
        print("STAGE 1 - EVENTS.  Return after an up-spike, net of all tradable names that")
        print("day, minus the same measure on every other name-day.  Negative = gives it back.")
        print("=" * 104, flush=True)
        held = pd.DataFrame(False, index=close.index, columns=close.columns)
        for pk in live.values():
            tgt = pd.Series({d: pk[d] for d in sorted(pk)}, dtype=object).reindex(close.index).ffill()
            for d, names in tgt.dropna().items():
                held.loc[d, [n for n in names if n in held.columns]] = True
        ev_pool = event_study(prices, z, tmask, defensive, args.horizons).assign(universe="pool")
        ev_held = event_study(prices, z, tmask, defensive, args.horizons, held).assign(universe="held")
        ev = pd.concat([ev_pool, ev_held])
        ev.to_csv(REPO_ROOT / OUT_EVENTS, index=False)
        def cell(sub, **k):
            q = sub
            for c, v in k.items():
                q = q[q[c] == v]
            return f"{q['diff'].iloc[0]:+7.2%} ({q['t'].iloc[0]:+5.1f})" if len(q) else f"{'n/a':>15}"

        trigs = ["z>=3", "z>=4", "z>=5", "ret>=15%", "ret>=20%", "ret>=30%"]
        for uni in ("pool", "held"):
            sub = ev[(ev.universe == uni) & (ev.split == "all") & (ev.half == "both")]
            print(f"\n  {uni.upper()}, whole record: diff (t).  'overnight' = spike close -> next open")
            print(f"    {'trigger':<9}{'n':>7}  {'overnight':>15}"
                  + "".join(f"{f'open->{h}d':>16}" for h in args.horizons)
                  + "".join(f"{f'close->{h}d':>16}" for h in (1, 10)))
            for t in trigs:
                n = sub[(sub.trigger == t) & (sub.entry == "next open")]["n"]
                print(f"    {t:<9}{int(n.iloc[0]) if len(n) else 0:>7}  "
                      f"{cell(sub, trigger=t, entry='overnight'):>15}"
                      + "".join(f" {cell(sub, trigger=t, entry='next open', h=h):>15}" for h in args.horizons)
                      + "".join(f" {cell(sub, trigger=t, entry='spike close', h=h):>15}" for h in (1, 10)))
        sub = ev[(ev.universe == "pool") & (ev.split == "all")]
        print("\n  POOL by period - has the giveback moved into the overnight lately?  diff (t)")
        print(f"    {'trigger':<9}{'period':<7}{'overnight':>16}{'open->1d':>16}{'open->10d':>16}"
              f"{'close->10d':>16}")
        for t in ("z>=3", "z>=4", "z>=5", "ret>=20%"):
            for per in ("H1", "H2", "2021+"):
                print(f"    {t:<9}{per:<7}"
                      f" {cell(sub, trigger=t, half=per, entry='overnight'):>15}"
                      f" {cell(sub, trigger=t, half=per, entry='next open', h=1):>15}"
                      f" {cell(sub, trigger=t, half=per, entry='next open', h=10):>15}"
                      f" {cell(sub, trigger=t, half=per, entry='spike close', h=10):>15}")
        sub = ev[(ev.universe == "pool") & (ev.half == "both") & (ev.entry == "next open") & (ev.h == 10)]
        print("\n  POOL, open->10d: news-like (gap-led) vs intraday spikes.  diff (t)")
        for t in ("z>=3", "z>=4", "z>=5", "ret>=20%"):
            print(f"    {t:<9} gap-led {cell(sub, trigger=t, split='gap-led')}   "
                  f"intraday-led {cell(sub, trigger=t, split='intraday-led')}")

    if args.stage == "events":
        return 0

    # ---------------- stage 2 ----------------
    R = rules()
    print("\n" + "=" * 104)
    print(f"STAGE 2 - PORTFOLIO.  {len(calendars)} phases x {len(R)} rules, against buy-and-hold.")
    print("=" * 104, flush=True)
    rows = []
    for (wd, wk), rot in calendars:
        t0 = time.time()
        pk = live if (wd, wk) == calendars[0][0] else picks_for(rot)
        base, _ = run_book(P, pk, flat, "drift")
        reset, _ = run_book(P, pk, flat, "reset")
        years = len(base) / 252
        for name, r, acts in [("buy-and-hold", base, 0), ("daily reset", reset, 0)] + \
                [(rl.name, *run_book(P, pk, flat, "drift", rl)) for rl in R]:
            m = calculate_performance_metrics(r, risk_free_rate=cfg.execution.risk_free_rate)
            rows.append({"Arm": name, "Weekday": wd, "AnchorWeek": wk, "CAGR": m["cagr"],
                         "Sharpe": m["sharpe_ratio"], "MaxDD": m["max_drawdown"],
                         "Actions/yr": acts / years})
        print(f"  phase wd{wd} w{wk}: {time.time() - t0:.0f}s", flush=True)
    ph = pd.DataFrame(rows)
    ph.to_csv(REPO_ROOT / OUT_PHASES, index=False)

    b = ph[ph.Arm == "buy-and-hold"].set_index(["Weekday", "AnchorWeek"])
    print(f"\n  {'arm':<22}{'CAGR':>8}{'dCAGR':>8}{'won':>7}{'Sharpe':>8}{'dShrp':>7}"
          f"{'MaxDD':>8}{'acts/yr':>9}")
    for arm in ["buy-and-hold", "daily reset"] + [rl.name for rl in R]:
        a = ph[ph.Arm == arm].set_index(["Weekday", "AnchorWeek"])
        dc = a.CAGR - b.CAGR.reindex(a.index)
        ds = a.Sharpe - b.Sharpe.reindex(a.index)
        print(f"  {arm:<22}{a.CAGR.median():>8.2%}{dc.median():>+8.2%}"
              f"{int((dc > 0).sum()):>4}/{len(a):<2}{a.Sharpe.median():>8.2f}{ds.median():>+7.2f}"
              f"{a.MaxDD.median():>8.1%}{a['Actions/yr'].median():>9.1f}")
    print(f"\n  Exports: {OUT_EVENTS}, {OUT_PHASES}")
    print(f"Completed {datetime.now():%Y-%m-%d %H:%M:%S}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
