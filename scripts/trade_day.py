"""
The lean trade day: sells, then buys (rebalancing when drift calls for it), then
record what the broker holds.  Replaces the rebalance workbook (TODO, 2026-10-28).

Run after `run_live_trackj.py` and `run_live_combined.py` on a trade day:

    python scripts/trade_day.py sells
    python scripts/trade_day.py buys --cash-roth 10594.32 --cash-trad 45001.75 \\
                                     --total-roth 28665 --total-trad 186200
    python scripts/trade_day.py record --counts counts.csv

`sells` lists the rotating sleeve's orders by account, and refuses if the
record disagrees with the book (the other three sleeves, or the names held).
`buys` takes each account's cash once the sells have filled; with the totals it
first checks the record against the broker (shares x live price vs holdings
value) and refuses beyond --value-tol.  It rebalances the whole book when any
held name is more than --drift-name off target or the summed gap exceeds
--drift-total of the book; otherwise it buys only the new slots, at pooled
cash ÷ new slots.  --rebalance / --no-rebalance override the limits.
Every order prints its target dollars and the price used, so a high-priced name
or a drifted price can be rounded by hand.  `record` takes the broker's counts
after trading (a CSV of account,symbol,shares; account is Roth or Trad),
compares them with the record plus today's plan and with the book, and only
then makes them the record.

`convert` applies corporate_actions.csv to the record after a buyout or a
ticker change (IRDM into RKLB, 2026-12-17): the share counts and the sleeves.
Shares received that way are held until their sleeves rotate, never topped up.

`seed --counts FILE` starts the record from counts that already match the
current book (done 2026-12-09).

Holdings and the plan live in private/ (git-ignored).  Exit codes: 0 done, 1
refused (read the reason), 2 printed with something to look at.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum import tradeday as td  # noqa: E402
from momentum.heldbook import load_actions, rename  # noqa: E402

PRIVATE = REPO_ROOT / "private"
POSITIONS = PRIVATE / "positions.csv"
HELD = PRIVATE / "held_sleeves.json"
PLAN = PRIVATE / "trade_plan.json"
ARCHIVE = PRIVATE / "positions"
BOOK = REPO_ROOT / "live" / "trackj_book.json"


def load_book():
    b = json.loads(BOOK.read_text())
    lr = b["last_rotation"]
    return b, {k: v["names"] for k, v in lr["sleeves"].items()}, str(lr["sleeve"])


def load_held():
    d = json.loads(HELD.read_text())
    return d["sleeves"], d.get("other", [])


def hold_names(held):
    """Shares a buyout paid for a held Track J name: kept, never topped up."""
    return sorted(set(load_actions(date.today())["new"]) & set(td.slot_counts(held)))


def market_open(now=None) -> bool:
    from momentum.data import _et_now
    now = now or _et_now()
    return now.weekday() < 5 and time(9, 45) <= now.time() < time(16, 0)


def live_prices(symbols, fallback):
    """Last trade from Yahoo; the book's close where that fails, said out loud.

    In market hours a quote more than 30 minutes old is called out: when Yahoo
    is down it serves an old price that looks like any other."""
    import time as clock
    import yfinance as yf
    out, stale, old, opened = {}, [], [], market_open()
    for s in sorted(set(symbols)):
        try:
            t = yf.Ticker(s)
            p = float(t.fast_info["last_price"])
            if not p > 0:                              # catches NaN too
                raise ValueError("no price")
            out[s] = p
            when = t.get_history_metadata().get("regularMarketTime") if opened else None
            if when and clock.time() - float(when) > 1800:
                old.append(s)
        except Exception:
            if s not in fallback:
                raise SystemExit(f"no price for {s}")
            out[s], stale = float(fallback[s]), stale + [s]
    if stale:
        print(f"  (book close used for {', '.join(stale)}: no live price)")
    if old:
        print(f"  *** quotes over 30 minutes old: {', '.join(old)} - check these at the broker ***")
    return out


def settings(a) -> td.Settings:
    return td.Settings(drift_name=a.drift_name, drift_total=a.drift_total,
                       min_trade=a.min_trade, value_tol=a.value_tol, rounding=a.rounding)


def cmd_seed(a) -> int:
    b, book, _ = load_book()
    h = td.load_positions(Path(a.counts))
    other = a.other or []
    _, problems = td.reconcile(h, h, book, other)
    if problems:
        print("*** refused: the counts do not match the book ***\n  " + "\n  ".join(problems))
        return 1
    td.save_positions(h, POSITIONS)
    HELD.write_text(json.dumps({"as_of": b["signal_session"], "sleeves": book, "other": other}, indent=1))
    print(f"Record started: {POSITIONS.name} ({len(td.names_held(h))} names), "
          f"{HELD.name} (sleeves as of {b['signal_session']})")
    return 0


def cmd_convert(a) -> int:
    """Corporate actions into the record: counts, sleeves and the cash to expect."""
    actions, h = load_actions(date.today()), td.load_positions(POSITIONS)
    held, other = load_held()
    todo = [x for x in actions.itertuples() if x.old in td.names_held(h)]
    if not todo:
        print("Nothing to convert: no held name is in corporate_actions.csv.")
        return 0
    for x in todo:
        for acct in td.ACCOUNTS:
            n = h[acct].pop(x.old, 0)
            if not n:
                continue
            got = int(n * x.ratio + 1e-9)
            if got:
                h[acct][x.new] = h[acct].get(x.new, 0) + got
            print(f"{acct}: {n} {x.old} -> {got} {x.new} and ${n * x.cash:,.2f} cash")
        held = {k: rename(v, actions[actions['old'] == x.old]) for k, v in held.items()}
    ARCHIVE.mkdir(exist_ok=True)
    stamp = date.today().isoformat()
    shutil.copy(POSITIONS, ARCHIVE / f"positions_before_convert_{stamp}.csv")
    shutil.copy(HELD, ARCHIVE / f"held_sleeves_before_convert_{stamp}.json")
    td.save_positions(h, POSITIONS)
    d = json.loads(HELD.read_text())
    HELD.write_text(json.dumps(dict(d, sleeves=held), indent=1))
    print(f"Record converted; the files as they were are in {ARCHIVE}.")
    return 0


def cmd_sells(a) -> int:
    b, book, rotating = load_book()
    if len(book[rotating]) < b.get("top_n", 8):
        print(f"*** refused: sleeve {rotating} has only {len(book[rotating])} names - the book was built "
              "on bad prices; re-run run_live_trackj.py --no-cache ***")
        return 1
    held, other = load_held()
    h = td.load_positions(POSITIONS)
    print(f"Book: signal session {b['signal_session']}, sleeve {rotating} rotated "
          f"({', '.join(book[rotating])})")
    problems = td.check_record(h, held, book, rotating, other)
    if problems:
        print("\n*** refused: the record and the book disagree - sort this out before selling ***")
        print("  " + "\n  ".join(problems))
        return 1
    orders = td.plan_sells(h, held, book)
    prices = live_prices([o.symbol for o in orders], b.get("prices", {})) if orders else {}
    td.price_sells(orders, prices)
    print()
    print(td.format_orders(orders, "Sells") if orders else "Nothing to sell: the record already matches the book.")
    PLAN.write_text(json.dumps({"session": b["signal_session"], "made": date.today().isoformat(),
                                "sells": td.to_json(orders), "buys": []}, indent=1))
    return 0


def cmd_buys(a) -> int:
    b, book, _ = load_book()
    held, other = load_held()
    plan = json.loads(PLAN.read_text())
    if plan["session"] != b["signal_session"]:
        print(f"*** refused: the sell plan is for {plan['session']}, the book for {b['signal_session']} "
              "- run `sells` again ***")
        return 1
    h = td.apply(td.load_positions(POSITIONS), td.from_json(plan["sells"]))
    cash = {"Roth": a.cash_roth, "Trad": a.cash_trad}
    st = settings(a)
    prices = live_prices(td.names_held(h) | set(td.slot_counts(book)), b.get("prices", {}))
    status = 0

    if a.total_roth is not None and a.total_trad is not None:
        print("CHECK  recorded shares x live price vs the broker's holdings value")
        bad = False
        for acct, ours, broker, gap in td.check_values(h, prices, {"Roth": a.total_roth, "Trad": a.total_trad},
                                                       cash):
            ok = abs(gap) <= st.value_tol
            bad |= not ok
            print(f"  {acct:4}  ours ${ours:,.0f}  broker ${broker:,.0f}  {gap:+.2%}  {'ok' if ok else 'OFF'}")
        if bad:
            print(f"*** refused: more than {st.value_tol:.0%} apart - a count in the record is wrong. "
                  "Send the broker's positions and re-seed. ***")
            return 1
    else:
        print("  (no --total-roth/--total-trad: the record is not checked against the broker)")
        status = 2

    hold = hold_names(held)
    new, n_slots = td.set_aside(book, hold, st)
    if hold:
        print("Held as is, not topped up: " + ", ".join(
            f"{s} ({td.total_shares(h, s)} shares, ${td.total_shares(h, s) * prices[s]:,.0f})" for s in hold))
    track_j = sum(td.total_shares(h, s) * prices[s] for s in new) + sum(cash.values())
    carried = {s: n for s, n in td.held_slot_counts(held, book).items() if s in new}
    table = td.drift_table(h, prices, carried, track_j, n_slots)
    due, why = td.needs_rebalance(table, track_j, st)
    rebalance = due if a.rebalance is None else a.rebalance
    print(f"\nDRIFT  {why}")
    print(f"  -> {'REBALANCE' if rebalance else 'no rebalance'}"
          + ("" if a.rebalance is None else " (set by flag)"))

    orders, info = td.plan_buys(h, cash, prices, held, book, rebalance, st, hold)
    print(f"\nOne slot: ${info['per_slot']:,.0f}"
          + (f" (household Track J value ÷ {info['slots']})" if rebalance else " (pooled cash ÷ new slots)"))
    if info.get("skipped"):
        print(f"Left alone (within ${st.min_trade:,.0f} of target; + is over): "
              + ", ".join(f"{s} {v:+,}" for s, v in info["skipped"].items()))
    trims = [o for o in orders if o.side == "sell"]
    if trims:
        print("\n" + td.format_orders(trims, "1. Trims - before the buys"))
    print("\n" + td.format_orders([o for o in orders if o.side == "buy" and o.account == "Roth"], "2. Roth buys"))
    print("\n" + td.format_orders([o for o in orders if o.side == "buy" and o.account == "Trad"],
                                  "3. Traditional buys - highest price first"))
    print("\nCash left: " + ", ".join(f"{k} ${v:,.2f}" for k, v in info["cash_left"].items()))
    plan["buys"] = td.to_json(orders)
    plan["rebalance"] = rebalance
    PLAN.write_text(json.dumps(plan, indent=1))
    return status


def cmd_record(a) -> int:
    b, book, _ = load_book()
    _, other = load_held()
    plan = json.loads(PLAN.read_text())
    before = td.load_positions(POSITIONS)
    expected = td.apply(td.apply(before, td.from_json(plan["sells"])), td.from_json(plan["buys"]))
    reported = td.load_positions(Path(a.counts))
    diffs, problems = td.reconcile(expected, reported, book, other)
    names = td.slot_counts(book)
    print(f"Book: {len(names)} names, {sum(names.values())} slots.  Held: {len(td.names_held(reported))} names.")
    print("Counts that differ from the record plus today's plan:")
    print(diffs.to_string(index=False) if len(diffs) else "  none")
    if problems:
        print("\n*** refused: " + "; ".join(problems) + " - nothing written ***")
        return 1
    ARCHIVE.mkdir(exist_ok=True)
    stamp = date.today().isoformat()
    shutil.copy(POSITIONS, ARCHIVE / f"positions_before_{stamp}.csv")
    td.save_positions(reported, POSITIONS)
    shutil.copy(POSITIONS, ARCHIVE / f"positions_{stamp}.csv")
    HELD.write_text(json.dumps({"as_of": b["signal_session"], "sleeves": book, "other": other}, indent=1))
    PLAN.rename(ARCHIVE / f"trade_plan_{stamp}.json")
    print(f"\nRecorded: {POSITIONS.name} and {HELD.name} now reflect {stamp}; "
          f"the plan and both position files are kept in {ARCHIVE}.")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")      # the ⚠ flags; Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed", help="start the record from counts matching the current book")
    p.add_argument("--counts", required=True)
    p.add_argument("--other", nargs="*", help="held names outside Track J to leave alone (Track K)")
    sub.add_parser("convert", help="apply corporate_actions.csv to the record (a buyout, a new ticker)")
    sub.add_parser("sells", help="the rotating sleeve's sells")
    p = sub.add_parser("buys", help="trims and buys, from each account's cash after the sells")
    p.add_argument("--cash-roth", type=float, required=True)
    p.add_argument("--cash-trad", type=float, required=True)
    p.add_argument("--total-roth", type=float, help="account value, to check the record")
    p.add_argument("--total-trad", type=float)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rebalance", dest="rebalance", action="store_true", default=None)
    g.add_argument("--no-rebalance", dest="rebalance", action="store_false")
    d = td.Settings()
    p.add_argument("--drift-name", type=float, default=d.drift_name, help="per-name limit (0.25 = 25%%)")
    p.add_argument("--drift-total", type=float, default=d.drift_total, help="summed-gap limit, share of book")
    p.add_argument("--min-trade", type=float, default=d.min_trade, help="skip adjustments under this ($)")
    p.add_argument("--value-tol", type=float, default=d.value_tol, help="record vs broker tolerance")
    p.add_argument("--rounding", default=d.rounding, choices=["carry", "alternate", "nearest"],
                   help="share rounding in execution order (carry: toward the running gap)")
    p = sub.add_parser("record", help="make the broker's counts the record, after checking them")
    p.add_argument("--counts", required=True)
    a = ap.parse_args()
    return {"seed": cmd_seed, "convert": cmd_convert, "sells": cmd_sells, "buys": cmd_buys, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
