"""
The lean trade day: holdings in, bulleted orders out, holdings reconciled.

WHY IT EXISTS

The rebalance workbook (`rebalance_book.py`) was shelved on 2026-10-28: its
Holdings went stale after 9/30 and a wrong-sleeve sale on 10/13 went
unnoticed.  The rotations since were run as a conversation — positions, sells,
Track K, cash, buys — which was quicker and caught that error.  This is that
conversation as code, with the checks it relied on made hard.

THE RECORD (private/, git-ignored)

    positions.csv       account, symbol, shares — what the broker holds now
    held_sleeves.json   the Track J sleeves as actually held, plus any other
                        holdings to leave alone (a Track K position)
    trade_plan.json     the orders planned today, so `record` can compare

THE STEPS

    sells   diff the held sleeves against the book: the rotating sleeve's
            names leave, a name another sleeve still holds sells only the
            leaving sleeve's share.  Refuses when the other three sleeves or
            the held names disagree with the record — the 10/13 check.
    buys    from each account's cash (and totals, to check the record against
            the broker): either the new slots at proceeds ÷ new slots, or —
            when drift crosses a limit — a full rebalance to household ÷ 32 per
            slot.  Rebalancing only ever happens at a rotation (James,
            2026-12-01: never off-cycle).
    record  the counts after trading, compared with the record plus the plan
            and with the book, then written as the new record.

PLACEMENT ACROSS THE TWO IRAs (James, 2026-10-28)

A name already in an account stays there.  The Roth is the smaller account, so
it is filled first: names it already holds, then new names whole, highest price
first; the cheapest remaining new name is split to use the rest.  At most one
new name is split.  Everything else goes to the Traditional, where the cheapest
buy is bought last with whatever is left.

All limits are in `Settings` and are flags on the script.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

ACCOUNTS = ("Roth", "Trad")

Holdings = Dict[str, Dict[str, int]]      # account -> symbol -> shares
Sleeves = Dict[str, List[str]]            # sleeve id -> names


@dataclass(frozen=True)
class Settings:
    drift_name: float = 0.25     # rebalance when any name is this far off its target...
    drift_total: float = 0.10    # ...or the summed absolute gap exceeds this share of the book
    min_trade: float = 500.0     # skip adjustments smaller than this; never skips an exit or a new name
    value_tol: float = 0.01      # recorded shares x price must match the broker within this
    slots: int = 32
    rounding: str = "carry"      # how each buy's share count is rounded, in execution order:
    # carry      round whichever way brings the account's running over/under back toward zero,
    #            so one pricey share is repaid by the next buy (default, 2026-12-09)
    # alternate  odd buys down, even buys up (James's proposal; measured worse: order, not
    #            price, decides which way a $700 share rounds)
    # nearest    plain rounding
    # On 2,000 random trade days the worst running gap was, median / 90th pct: carry $164 /
    # $304, nearest $213 / $468, alternate $329 / $703; the gap left at the end, median:
    # carry $5, nearest $149, alternate $184.


@dataclass
class Order:
    account: str
    symbol: str
    side: str                    # "sell" or "buy"
    shares: int
    held: int = 0                # shares held in this account before the order
    dollars: float = 0.0         # shares x price
    target: float = 0.0          # the dollars this order is meant to move; printed so that a
    price: float = 0.0           # high-priced name or a drifted price can be judged by hand
    flags: List[str] = field(default_factory=list)


# --- the record ---------------------------------------------------------------

def load_positions(path: Path) -> Holdings:
    df = pd.read_csv(path)
    h: Holdings = {a: {} for a in ACCOUNTS}
    for r in df.itertuples():
        if r.account not in h:
            raise ValueError(f"{path}: unknown account {r.account!r} (use {', '.join(ACCOUNTS)})")
        if int(r.shares):
            h[r.account][r.symbol] = h[r.account].get(r.symbol, 0) + int(r.shares)
    return h


def save_positions(h: Holdings, path: Path) -> None:
    rows = [(a, s, n) for a in ACCOUNTS for s, n in sorted(h[a].items()) if n]
    pd.DataFrame(rows, columns=["account", "symbol", "shares"]).to_csv(path, index=False)


def names_held(h: Holdings) -> set:
    return {s for a in ACCOUNTS for s, n in h[a].items() if n}


def total_shares(h: Holdings, s: str) -> int:
    return sum(h[a].get(s, 0) for a in ACCOUNTS)


def slot_counts(sleeves: Sleeves) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for names in sleeves.values():
        for s in names:
            out[s] = out.get(s, 0) + 1
    return out


def apply(h: Holdings, orders: Iterable[Order]) -> Holdings:
    out = {a: dict(h[a]) for a in ACCOUNTS}
    for o in orders:
        n = out[o.account].get(o.symbol, 0) + (o.shares if o.side == "buy" else -o.shares)
        if n < 0:
            raise ValueError(f"{o.account} {o.symbol}: selling {o.shares} of {out[o.account].get(o.symbol, 0)}")
        out[o.account][o.symbol] = n
    return {a: {s: n for s, n in out[a].items() if n} for a in ACCOUNTS}


# --- step 1: sells ------------------------------------------------------------

def check_record(h: Holdings, held: Sleeves, book: Sleeves, rotating: str,
                 other: Iterable[str] = ()) -> List[str]:
    """Everything that must agree before a sell list can be trusted."""
    problems = []
    for k in sorted(set(held) | set(book)):
        if k != rotating and sorted(held.get(k, [])) != sorted(book.get(k, [])):
            problems.append(f"sleeve {k}: held {sorted(held.get(k, []))} but the book has "
                            f"{sorted(book.get(k, []))} - only sleeve {rotating} should change")
    expect = set(slot_counts(held)) | set(other)
    have = names_held(h)
    if have - expect:
        problems.append(f"held but in no held sleeve: {sorted(have - expect)}")
    if expect - have:
        problems.append(f"in a held sleeve but not held: {sorted(expect - have)}")
    return problems


def plan_sells(h: Holdings, held: Sleeves, book: Sleeves) -> List[Order]:
    """The leaving sleeve's share of every name whose slot count falls.

    A partial sell comes out of the smaller lot first, so a name held in both
    accounts tends toward one account.
    """
    old, new = slot_counts(held), slot_counts(book)
    orders = []
    for s in sorted(old):
        o, n = old[s], new.get(s, 0)
        if n >= o:
            continue
        total = total_shares(h, s)
        sell = total if n == 0 else round(total * (o - n) / o)
        both = all(h[a].get(s, 0) for a in ACCOUNTS)
        for a in sorted(ACCOUNTS, key=lambda a: h[a].get(s, 0)):
            lot = h[a].get(s, 0)
            q = min(lot, sell)
            if q <= 0:
                continue
            flags = []
            if q < lot:
                flags.append("partial")
            if n > 0:
                flags.append(f"another sleeve keeps {total - sell}")
            if both:
                flags.append("both accounts")
            orders.append(Order(a, s, "sell", q, held=lot, flags=flags))
            sell -= q
    return orders


def price_sells(orders: List[Order], prices: Dict[str, float]) -> List[Order]:
    for o in orders:
        o.price = prices[o.symbol]
        o.dollars = o.target = o.shares * o.price
    return orders


# --- step 2: drift and buys ---------------------------------------------------

def drift_table(h: Holdings, prices: Dict[str, float], slots: Dict[str, int],
                track_j_value: float, n_slots: int) -> pd.DataFrame:
    per_slot = track_j_value / n_slots
    rows = []
    for s in sorted(slots):
        value = total_shares(h, s) * prices[s]
        target = slots[s] * per_slot
        rows.append((s, slots[s], value, target, value - target,
                     value / target - 1 if total_shares(h, s) else float("nan")))
    return pd.DataFrame(rows, columns=["symbol", "slots", "value", "target", "gap", "gap_pct"]
                        ).set_index("symbol")


def held_slot_counts(held: Sleeves, book: Sleeves) -> Dict[str, int]:
    """The slots each name carries through the rotation: what drift is measured on.

    A name the new sleeve also buys (DK on 12-08) is short of its new target
    only because a slot was added; that is the rotation, not drift.
    """
    old, new = slot_counts(held), slot_counts(book)
    return {s: min(old[s], new[s]) for s in old if min(old[s], new.get(s, 0)) > 0}


def set_aside(sleeves: Sleeves, hold: Iterable[str], st: Settings) -> Tuple[Dict[str, int], int]:
    """(slots without the `hold` names, slots left to share the rest of the money).

    `hold` is what a buyout paid in shares for a Track J name (RKLB for IRDM,
    2026-12-17).  It keeps the old name's place and is sold when its sleeves
    rotate, but the model never picked it, so it is never topped up or trimmed;
    its cash part spreads over the other slots.
    """
    slots = slot_counts(sleeves)
    held = {s: slots.pop(s) for s in set(hold) if s in slots}
    return slots, st.slots - sum(held.values())


def needs_rebalance(table: pd.DataFrame, track_j_value: float,
                    st: Settings) -> Tuple[bool, str]:
    """Drift over a table built on `held_slot_counts`."""
    held = table.dropna(subset=["gap_pct"])
    worst = held["gap_pct"].abs().max() if len(held) else 0.0
    total = held["gap"].abs().sum() / track_j_value
    name = held["gap_pct"].abs().idxmax() if len(held) else "-"
    why = (f"largest gap {name} {held['gap_pct'].get(name, 0):+.0%} (limit ±{st.drift_name:.0%}); "
           f"total gap {total:.1%} of the book (limit {st.drift_total:.0%})")
    return bool(worst > st.drift_name or total > st.drift_total), why


def _shares(dollars: float, price: float, k: int, running: float, budget: float,
            rule: str) -> int:
    """Shares for the k-th buy (1-based) in an account's execution order, given
    how far that account's earlier buys are over (+) or under (-) their targets."""
    x = dollars / price
    lo, hi = math.floor(x), math.ceil(x)
    if rule == "carry":
        n = lo if abs(running + lo * price - dollars) <= abs(running + hi * price - dollars) else hi
    elif rule == "alternate":
        n = lo if k % 2 else hi
    elif rule == "nearest":
        n = round(x)
    else:
        raise ValueError(f"unknown rounding rule {rule!r}")
    while n > 0 and n * price > budget + 1e-9:
        n -= 1
    return n


def _place(amounts: Dict[str, float], h: Holdings, cash: Dict[str, float],
           prices: Dict[str, float], st: Settings) -> List[Order]:
    held_anywhere = names_held(h)
    by_price = sorted(amounts, key=lambda s: -prices[s])
    roth, orders = cash["Roth"], []
    placed: Dict[str, float] = {}
    k = {"Roth": 0, "Trad": 0}
    run = {"Roth": 0.0, "Trad": 0.0}

    def whole(s, budget):
        k["Roth"] += 1
        n = _shares(amounts[s], prices[s], k["Roth"], run["Roth"], budget, st.rounding)
        run["Roth"] += n * prices[s] - amounts[s]
        return n

    # the Roth: names it holds, then new names whole, then one split
    for pool in ([s for s in by_price if h["Roth"].get(s)],
                 [s for s in by_price if s not in held_anywhere]):
        for s in pool:
            if s in placed or amounts[s] > roth:
                continue
            n = whole(s, roth)
            if n:
                orders.append(Order("Roth", s, "buy", n, held=h["Roth"].get(s, 0), dollars=n * prices[s],
                                    target=amounts[s], price=prices[s]))
                roth -= n * prices[s]
                placed[s] = amounts[s]
    split = None
    rest = [s for s in by_price if s not in placed]
    candidates = [s for s in rest if s not in held_anywhere] or rest
    if candidates and roth >= st.min_trade:
        split = min(candidates, key=lambda s: prices[s])
        n = min(math.floor(roth / prices[split]), round(amounts[split] / prices[split]))
        if n:
            orders.append(Order("Roth", split, "buy", n, held=h["Roth"].get(split, 0),
                                dollars=n * prices[split], target=roth, price=prices[split],
                                flags=["split"]))
            roth -= n * prices[split]
            placed[split] = n * prices[split]

    # the Traditional: everything else, the cheapest last with what is left
    trad = cash["Trad"]
    todo = [s for s in by_price if amounts[s] - placed.get(s, 0) > 1e-9]
    filler = min(todo, key=lambda s: prices[s]) if todo else None
    for s in [s for s in todo if s != filler] + ([filler] if filler else []):
        want = amounts[s] - placed.get(s, 0)
        if s == filler:
            n = math.floor(trad / prices[s])
        else:
            k["Trad"] += 1
            n = _shares(want, prices[s], k["Trad"], run["Trad"], trad, st.rounding)
            run["Trad"] += n * prices[s] - want
        if n <= 0:
            continue
        flags = (["split"] if s == split else []) + (["filler"] if s == filler else [])
        if s != split and h["Roth"].get(s) and not h["Trad"].get(s):
            flags.append("both accounts")
        orders.append(Order("Trad", s, "buy", n, held=h["Trad"].get(s, 0),
                            dollars=n * prices[s], target=trad if s == filler else want,
                            price=prices[s], flags=flags))
        trad -= n * prices[s]
    return orders


def plan_buys(h: Holdings, cash: Dict[str, float], prices: Dict[str, float],
              held: Sleeves, book: Sleeves, rebalance: bool = False,
              st: Settings = Settings(), hold: Iterable[str] = ()) -> Tuple[List[Order], dict]:
    """Orders after the sells, from each account's cash.

    `h` is the holdings after the sells.  Without a rebalance only the new
    slots are bought, at pooled cash ÷ new slots.  With one, every name goes to
    its slots x (Track J value ÷ 32): trims first, out of the larger lot.
    Track J's value is its names plus all cash; anything held outside the book
    (a Track K position) is left out of it and left alone, and so are the
    `hold` names with their slots (see `set_aside`).
    """
    old = slot_counts(held)
    new, n_slots = set_aside(book, hold, st)
    pooled = cash["Roth"] + cash["Trad"]
    track_j = sum(total_shares(h, s) * prices[s] for s in new) + pooled
    info = {"track_j_value": track_j, "per_slot": track_j / n_slots, "slots": n_slots}
    cash = dict(cash)
    orders: List[Order] = []
    if not rebalance:
        added = {s: new[s] - old.get(s, 0) for s in new if new[s] > old.get(s, 0)}
        per = pooled / sum(added.values())
        info["per_slot"] = per
        amounts = {s: k * per for s, k in added.items()}
    else:
        table = drift_table(h, prices, new, track_j, n_slots)
        amounts = {}
        for s, r in table.iterrows():
            if total_shares(h, s) == 0:
                amounts[s] = r.target
            elif r.gap > st.min_trade:                  # over target: trim
                a = max(ACCOUNTS, key=lambda a: h[a].get(s, 0))
                n = min(round(r.gap / prices[s]), h[a][s])
                flags = ["partial"] + (["both accounts"] if all(h[b].get(s) for b in ACCOUNTS) else [])
                orders.append(Order(a, s, "sell", n, held=h[a][s], dollars=n * prices[s],
                                    target=r.gap, price=prices[s], flags=flags))
                cash[a] += n * prices[s]
            elif r.gap < -st.min_trade:                 # under target: top up
                amounts[s] = -r.gap
        info["skipped"] = {s: round(r.gap) for s, r in table.iterrows()
                           if total_shares(h, s) and abs(r.gap) <= st.min_trade}
    orders += _place(amounts, h, cash, prices, st)
    info["amounts"] = amounts
    info["cash_left"] = {a: cash[a] - sum(o.dollars for o in orders if o.account == a and o.side == "buy")
                         for a in ACCOUNTS}
    return orders, info


def check_values(h: Holdings, prices: Dict[str, float], totals: Dict[str, float],
                 cash: Dict[str, float]) -> List[Tuple[str, float, float, float]]:
    """Recorded shares x price against the broker's holdings value, per account."""
    out = []
    for a in ACCOUNTS:
        ours = sum(n * prices[s] for s, n in h[a].items())
        broker = totals[a] - cash[a]
        gap = ours / broker - 1 if broker else (0.0 if ours == 0 else float("inf"))
        out.append((a, ours, broker, gap))
    return out


# --- step 3: record -----------------------------------------------------------

def reconcile(expected: Holdings, reported: Holdings, book: Sleeves,
              other: Iterable[str] = ()) -> Tuple[pd.DataFrame, List[str]]:
    rows = []
    for a in ACCOUNTS:
        for s in sorted(set(expected[a]) | set(reported[a])):
            e, r = expected[a].get(s, 0), reported[a].get(s, 0)
            if e != r:
                rows.append((a, s, e, r, r - e))
    diffs = pd.DataFrame(rows, columns=["account", "symbol", "expected", "reported", "diff"])
    want, have = set(slot_counts(book)) | set(other), names_held(reported)
    problems = []
    if want - have:
        problems.append(f"in the book but not held: {sorted(want - have)}")
    if have - want:
        problems.append(f"held but not in the book: {sorted(have - want)}")
    return diffs, problems


def format_orders(orders: List[Order], title: str) -> str:
    lines = [f"## {title}"]
    for a in ACCOUNTS:
        mine = [o for o in orders if o.account == a]
        if not mine:
            continue
        lines.append(f"\n**{'Roth' if a == 'Roth' else 'Traditional'}**")
        running = 0.0                # buys over (+) or under (-) their targets so far
        for o in mine:
            warn = any(f in o.flags for f in ("partial", "both accounts", "split"))
            if o.side == "sell":
                what = (f"sell **all {o.shares}**" if o.shares == o.held
                        else f"sell **{o.shares} of {o.held}**, keep {o.held - o.shares}")
            else:
                what = f"buy **{o.shares}**" + (" (cash left)" if "filler" in o.flags else "")
            notes = []
            if "partial" in o.flags:
                notes.append("PARTIAL")
            notes += [f for f in o.flags if f.startswith("another sleeve")]
            if "both accounts" in o.flags:
                notes.append("held in BOTH accounts - only this account's line here")
            if "split" in o.flags:
                notes.append("SPLIT across both accounts")
            if "filler" in o.flags:
                notes.append("buy last")
            tail = f" - {'; '.join(notes)}" if notes else ""
            size = (f" - target ${o.target:,.0f} at ${o.price:,.2f} (= ${o.dollars:,.0f})"
                    if o.price else "")
            if o.side == "buy" and o.price and "filler" not in o.flags:
                running += o.dollars - o.target
                size += f", running {'+' if running >= 0 else '-'}${abs(running):,.0f}"
            lines.append(f"- {'⚠ ' if warn else ''}{o.symbol}: {what}{size}{tail}")
    return "\n".join(lines)


def to_json(orders: List[Order]) -> list:
    return [asdict(o) for o in orders]


def from_json(rows: list) -> List[Order]:
    return [Order(**r) for r in rows]
