"""
Tests for the lean trade day (momentum/tradeday.py).

The two real cases it was built from are replayed: the 2026-12-09 rebalance
(holdings after sleeve 1 was sold, the cash James reported, the prices used that
day) and the 10/13 wrong-sleeve sale that the record check exists to catch.

Run:  python -m pytest tests/test_tradeday.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum import tradeday as td  # noqa: E402

# 2026-12-09, after sleeve 1 was sold: the book, the holdings, the cash, the prices
BOOK = {"0": ["GEO", "CAKE", "RHI", "WT", "MAN", "IRDM", "DK", "PTEN"],
        "1": ["PTEN", "WT", "CXW", "DK", "EQNR", "CF", "CGAU", "MU"],
        "2": ["MAN", "ROST", "OII", "STX", "WKC", "GEO", "AXGN", "CROX"],
        "3": ["CAKE", "VSAT", "ORKA", "GEO", "IRDM", "ATI", "NUE", "EAT"]}
HELD = dict(BOOK, **{"1": ["UMC", "WDC", "KLIC", "TSEM", "PBI", "CALY", "AMAT", "CNC"]})
AFTER_SELLS = {
    "Trad": {"ATI": 38, "AXGN": 145, "CAKE": 117, "CROX": 50, "DK": 111, "EAT": 36, "GEO": 369,
             "IRDM": 290, "MAN": 160, "NUE": 27, "OII": 159, "ORKA": 74, "PTEN": 596, "RHI": 149,
             "ROST": 28, "STX": 10, "VSAT": 99, "WKC": 45, "WT": 313},
    "Roth": {"GEO": 249, "MAN": 104, "WKC": 130}}
CASH = {"Roth": 10594.32, "Trad": 45001.75}
PX = {"ATI": 207.80, "AXGN": 62.44, "CAKE": 101.23, "CF": 118.07, "CGAU": 20.39, "CROX": 156.25,
      "CXW": 31.81, "DK": 56.40, "EAT": 203.84, "EQNR": 39.93, "GEO": 34.33, "IRDM": 46.13,
      "MAN": 46.06, "MU": 731.00, "NUE": 266.53, "OII": 35.15, "ORKA": 95.81, "PTEN": 10.78,
      "RHI": 36.74, "ROST": 194.54, "STX": 527.60, "VSAT": 69.15, "WKC": 36.50, "WT": 20.89}


def value(h, s):
    return td.total_shares(h, s) * PX[s]


def test_slot_counts_cover_32():
    slots = td.slot_counts(BOOK)
    assert sum(slots.values()) == 32 and slots["GEO"] == 3 and slots["PTEN"] == 2


def test_record_check_catches_the_wrong_sleeve():
    # 10/13: sleeve 2 sold instead of sleeve 1.  The record says sleeve 1's old
    # names are gone, but they are what is still held.
    held = dict(BOOK)
    h = {"Trad": {s: 10 for s in td.slot_counts(BOOK)} | {"KLIC": 5}, "Roth": {}}
    assert any("KLIC" in p for p in td.check_record(h, held, BOOK, "1"))
    # and a sleeve other than the rotating one that disagrees is refused
    other = dict(BOOK, **{"2": ["MAN", "ROST"]})
    assert any("sleeve 2" in p for p in td.check_record(h, other, BOOK, "1"))


def test_partial_sell_takes_the_smaller_lot_first():
    # 11/25: UMC held by sleeves 0 and 1, sleeve 0 rotates out of it
    held = {"0": ["UMC"], "1": ["UMC"]}
    book = {"0": ["X"], "1": ["UMC"]}
    h = {"Trad": {"UMC": 284}, "Roth": {"UMC": 473}}
    orders = td.plan_sells(h, held, book)
    assert sum(o.shares for o in orders) == round(757 / 2)
    assert orders[0].account == "Trad" and orders[0].shares == 284      # whole smaller lot first
    assert all("partial" in o.flags or o.shares == o.held for o in orders)
    assert all("both accounts" in o.flags for o in orders)
    left = td.apply(h, orders)
    assert left["Trad"] == {} and left["Roth"]["UMC"] == 757 - round(757 / 2)


def test_full_exit_sells_everything():
    orders = td.plan_sells({"Trad": {"KLIC": 21}, "Roth": {}}, {"1": ["KLIC"]}, {"1": ["CF"]})
    assert [(o.symbol, o.shares, o.flags) for o in orders] == [("KLIC", 21, [])]


def test_drift_triggers_on_dec_9():
    track_j = sum(value(AFTER_SELLS, s) for s in td.slot_counts(BOOK)) + sum(CASH.values())
    table = td.drift_table(AFTER_SELLS, PX, td.held_slot_counts(HELD, BOOK), track_j, 32)
    assert table.loc["DK", "slots"] == 1          # its new second slot is the rotation, not drift
    assert abs(table.loc["DK", "gap_pct"]) < 0.10
    due, why = td.needs_rebalance(table, track_j, td.Settings())
    assert due and "AXGN" in why                                        # +35% on the day
    assert not td.needs_rebalance(table, track_j, td.Settings(drift_name=0.5, drift_total=0.5))[0]


def test_dec_9_rebalance_replay():
    st = td.Settings()
    orders, info = td.plan_buys(AFTER_SELLS, CASH, PX, HELD, BOOK, rebalance=True, st=st)
    after = td.apply(AFTER_SELLS, orders)
    slot = info["per_slot"]
    assert slot == pytest.approx((sum(value(AFTER_SELLS, s) for s in PX) + sum(CASH.values())) / 32)
    # every book name held, nothing else, each near its target: a skipped gap
    # (under min_trade) or one share of rounding, plus the filler's shortfall
    slots = td.slot_counts(BOOK)
    assert td.names_held(after) == set(slots)
    filler = [o.symbol for o in orders if "filler" in o.flags]
    for s, k in slots.items():
        if s in filler:
            continue
        assert abs(value(after, s) - k * slot) <= st.min_trade + PX[s], s
    # trims only where the gap exceeded min_trade; same trims as the 12-09 plan
    assert {o.symbol for o in orders if o.side == "sell"} == {"ATI", "EAT", "CROX", "AXGN", "GEO"}
    assert [o.account for o in orders if o.symbol == "GEO" and o.side == "sell"] == ["Trad"]  # larger lot
    # cash: never overspent, and what is left is under one share of the filler
    for a in td.ACCOUNTS:
        assert -1e-6 <= info["cash_left"][a]
    assert info["cash_left"]["Trad"] < PX[filler[0]]
    # at most one new name split across the accounts
    new = set(slots) - td.names_held(AFTER_SELLS)
    split = [s for s in new if all(after[a].get(s) for a in td.ACCOUNTS)]
    assert len(split) <= 1
    # every buy carries the dollars it was meant to move and the price used
    assert all(o.target > 0 and o.price > 0 for o in orders)


def test_without_rebalance_only_new_slots_are_bought():
    orders, info = td.plan_buys(AFTER_SELLS, CASH, PX, HELD, BOOK, rebalance=False)
    added = {"PTEN": 1, "WT": 1, "DK": 1, "CXW": 1, "EQNR": 1, "CF": 1, "CGAU": 1, "MU": 1}
    assert info["per_slot"] == pytest.approx(sum(CASH.values()) / 8)
    assert all(o.side == "buy" for o in orders)
    assert {o.symbol for o in orders} == set(added)
    spent = {a: sum(o.dollars for o in orders if o.account == a) for a in td.ACCOUNTS}
    for a in td.ACCOUNTS:
        assert spent[a] <= CASH[a] + 1e-6


def test_reconcile_names_missing_and_extra():
    h = {"Trad": {s: 1 for s in td.slot_counts(BOOK) if s != "MU"} | {"UMC": 3}, "Roth": {}}
    diffs, problems = td.reconcile(h, h, BOOK)
    assert diffs.empty
    assert any("MU" in p for p in problems) and any("UMC" in p for p in problems)


def test_format_flags_partial_and_split():
    text = td.format_orders([td.Order("Trad", "ORKA", "sell", 74, held=148, dollars=7090,
                                      target=7090, price=95.81, flags=["partial"]),
                             td.Order("Roth", "CGAU", "buy", 127, dollars=2590, target=2600,
                                      price=20.39, flags=["split"])], "x")
    assert "⚠ ORKA: sell **74 of 148**, keep 74" in text and "PARTIAL" in text
    assert "⚠ CGAU" in text and "SPLIT" in text and "target $2,600 at $20.39" in text


def test_script_round_trip(tmp_path, monkeypatch, capsys):
    """sells -> buys -> record through the script, on the 12-08 rotation, with
    the files in a temp folder and fixed prices instead of Yahoo."""
    import importlib.util, json, types
    spec = importlib.util.spec_from_file_location("trade_day", REPO_ROOT / "scripts" / "trade_day.py")
    tdy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdy)
    book = tmp_path / "book.json"
    book.write_text(json.dumps({"signal_session": "2026-12-08", "prices": PX, "last_rotation": {
        "sleeve": 1, "sleeves": {k: {"names": v} for k, v in BOOK.items()}}}))
    for name, path in {"BOOK": book, "POSITIONS": tmp_path / "positions.csv",
                       "HELD": tmp_path / "held.json", "PLAN": tmp_path / "plan.json",
                       "ARCHIVE": tmp_path / "archive"}.items():
        monkeypatch.setattr(tdy, name, path)
    old = {"UMC": 378, "WDC": 40, "KLIC": 21, "TSEM": 10, "PBI": 101, "CALY": 92, "AMAT": 4, "CNC": 23}
    prices = dict(PX, **{s: 10.0 for s in old})
    monkeypatch.setattr(tdy, "live_prices", lambda symbols, fallback: prices)
    before = {"Trad": dict(AFTER_SELLS["Trad"], **{s: n for s, n in old.items() if s != "UMC"}),
              "Roth": dict(AFTER_SELLS["Roth"], UMC=378)}
    td.save_positions(before, tmp_path / "positions.csv")
    (tmp_path / "held.json").write_text(json.dumps({"sleeves": HELD, "other": []}))

    ns = types.SimpleNamespace
    assert tdy.cmd_sells(ns()) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert {o["symbol"] for o in plan["sells"]} == set(old)                 # sleeve 1, all of it
    assert all(o["shares"] == o["held"] for o in plan["sells"])
    st = td.Settings()
    args = ns(cash_roth=CASH["Roth"], cash_trad=CASH["Trad"], total_roth=None, total_trad=None,
              rebalance=None, drift_name=st.drift_name, drift_total=st.drift_total,
              min_trade=st.min_trade, value_tol=st.value_tol, rounding=st.rounding)
    assert tdy.cmd_buys(args) == 2                                           # 2: no broker totals given
    out = capsys.readouterr().out
    assert "REBALANCE" in out and "target $" in out
    # the broker's counts = exactly the plan; record must find no differences
    plan = json.loads((tmp_path / "plan.json").read_text())
    after = td.apply(td.apply(before, td.from_json(plan["sells"])), td.from_json(plan["buys"]))
    counts = tmp_path / "counts.csv"
    td.save_positions(after, counts)
    assert tdy.cmd_record(ns(counts=str(counts))) == 0
    assert "none" in capsys.readouterr().out
    assert json.loads((tmp_path / "held.json").read_text())["sleeves"] == BOOK
    # and the next sells, on the same book, has nothing to do
    assert tdy.cmd_sells(ns()) == 0
    assert "Nothing to sell" in capsys.readouterr().out


def _running_gaps(orders, account):
    mine = [o for o in orders if o.account == account and o.side == "buy"
            and not ({"filler", "split"} & set(o.flags))]
    running, out = 0.0, []
    for o in mine:
        running += o.dollars - o.target
        out.append(running)
    return mine, out


def test_carry_rounding_keeps_the_running_gap_small():
    """Each buy rounds toward cancelling the account's running over/under, so a
    pricey share is repaid by the next buy: never more than one share of the
    priciest name adrift, and no worse than plain rounding on the 12-09 day."""
    worst = {}
    for rule in ("carry", "nearest", "alternate"):
        orders, _ = td.plan_buys(AFTER_SELLS, CASH, PX, HELD, BOOK, rebalance=True,
                                 st=td.Settings(rounding=rule))
        worst[rule] = 0.0
        for a in td.ACCOUNTS:
            mine, gaps = _running_gaps(orders, a)
            if rule == "carry":
                assert all(abs(g) <= max(o.price for o in mine) for g in gaps)
            if rule == "alternate":            # odd down, even up, as specified
                for i, o in enumerate(mine, 1):
                    assert (o.dollars <= o.target + 1e-6) if i % 2 else (o.dollars + o.price > o.target)
            worst[rule] = max([worst[rule]] + [abs(g) for g in gaps])
    assert worst["carry"] <= worst["nearest"] and worst["carry"] <= worst["alternate"]
    orders, _ = td.plan_buys(AFTER_SELLS, CASH, PX, HELD, BOOK, rebalance=True)
    assert "running" in td.format_orders([o for o in orders if o.side == "buy"], "x")
    with pytest.raises(ValueError):
        td.plan_buys(AFTER_SELLS, CASH, PX, HELD, BOOK, rebalance=True, st=td.Settings(rounding="banker"))


def _with_rklb():
    swap = lambda d: {k: [("RKLB" if s == "IRDM" else s) for s in v] for k, v in d.items()}
    h = {a: dict(v) for a, v in AFTER_SELLS.items()}
    h["Trad"]["RKLB"] = int(h["Trad"].pop("IRDM") * 0.4)
    return h, swap(HELD), swap(BOOK), dict(PX, RKLB=61.0)


def test_buyout_shares_are_kept_and_their_cash_spreads():
    h, held, book, px = _with_rklb()
    assert h["Trad"]["RKLB"] == 116
    cash = dict(CASH, Trad=CASH["Trad"] + 290 * 27.0)
    orders, info = td.plan_buys(h, cash, px, held, book, rebalance=True, hold=["RKLB"])
    assert "RKLB" not in {o.symbol for o in orders} and info["slots"] == 30
    rest = sum(td.total_shares(h, s) * px[s] for s in td.slot_counts(book) if s != "RKLB")
    assert info["per_slot"] == pytest.approx((rest + sum(cash.values())) / 30)
    # without the hold it would have been topped up: the case this prevents
    assert "RKLB" in {o.symbol for o in td.plan_buys(h, cash, px, held, book, rebalance=True)[0]}
    # and when one of its two sleeves rotates, half of it is sold
    nxt = dict(book, **{"3": ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8"]})
    assert [o.shares for o in td.plan_sells(h, book, nxt) if o.symbol == "RKLB"] == [58]


def test_convert_and_the_short_sleeve_refusal(tmp_path, monkeypatch, capsys):
    import importlib.util, json, types
    spec = importlib.util.spec_from_file_location("trade_day", REPO_ROOT / "scripts" / "trade_day.py")
    tdy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdy)
    for name in ("BOOK", "POSITIONS", "HELD", "PLAN", "ARCHIVE"):
        monkeypatch.setattr(tdy, name, tmp_path / name.lower())
    td.save_positions(AFTER_SELLS, tmp_path / "positions")
    (tmp_path / "held").write_text(json.dumps({"as_of": "2026-12-08", "sleeves": BOOK, "other": []}))
    ns = types.SimpleNamespace()
    assert tdy.cmd_convert(ns) == 0
    assert "290 IRDM -> 116 RKLB and $7,830.00 cash" in capsys.readouterr().out
    after = td.load_positions(tmp_path / "positions")
    assert after["Trad"]["RKLB"] == 116 and "IRDM" not in after["Trad"]
    sl = json.loads((tmp_path / "held").read_text())["sleeves"]
    assert "RKLB" in sl["0"] and "RKLB" in sl["3"] and "IRDM" not in str(sl)
    assert tdy.hold_names(sl) == ["RKLB"]
    assert tdy.cmd_convert(ns) == 0 and "Nothing to convert" in capsys.readouterr().out
    # 12-22: a book with an empty rotating sleeve must not produce a sell list
    (tmp_path / "book").write_text(json.dumps({"signal_session": "2026-12-22", "top_n": 8, "last_rotation": {
        "sleeve": 2, "sleeves": {k: {"names": [] if k == "2" else v} for k, v in BOOK.items()}}}))
    assert tdy.cmd_sells(ns) == 1 and "bad prices" in capsys.readouterr().out
