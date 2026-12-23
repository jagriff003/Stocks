"""
The sleeves already bought are a fact, not something to re-derive.

Track J rebuilds every held sleeve from prices on each run.  That reproduces
what was bought only while the provider still serves every name's history.
IRDM was taken over on 2026-12-17, Yahoo dropped its history, and the rebuild
put MU and AVT in its two places: names never bought there.

So a sleeve whose rotation date is already in the last live book keeps the
names recorded there.  The rebuild is still compared with it, and a difference
that a corporate action does not explain is reported.

`corporate_actions.csv` (tracked) says what a held name turned into:
effective, old, new, ratio (new shares per old), cash (per old share), note.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import REPO_ROOT

ACTIONS_FILE = REPO_ROOT / "corporate_actions.csv"
SAME_SETUP = ("anchor", "every_weeks", "tranches", "top_n")


def load_actions(as_of=None, path: Path = ACTIONS_FILE) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=["effective", "old", "new", "ratio", "cash", "note"])
    df = pd.read_csv(path, parse_dates=["effective"]).sort_values("effective")
    return df[df["effective"] <= pd.Timestamp(as_of)] if as_of is not None else df


def rename(names: List[str], actions: pd.DataFrame) -> List[str]:
    out = list(names)
    for a in actions.itertuples():
        out = [a.new if n == a.old else n for n in out]
    return out


def keep_recorded(derived: Dict[int, List[str]], selected: Dict[int, pd.Timestamp],
                  prior: Optional[dict], setup: dict, actions: pd.DataFrame,
                  ) -> Tuple[Dict[int, List[str]], List[str], List[str]]:
    """(sleeves to use, lines to print, unexplained differences)."""
    out, lines, odd = dict(derived), [], []
    if not prior or any(prior.get(k) != setup.get(k) for k in SAME_SETUP):
        return out, ["no comparable earlier book: held sleeves rebuilt from prices"], odd
    was = prior["last_rotation"]["sleeves"]
    for j, names in derived.items():
        rec = was.get(str(j))
        if not rec or pd.Timestamp(rec["selected"]) != pd.Timestamp(selected[j]) or not rec["names"]:
            continue                                        # rotated since: today's pick stands
        # an action can only reach a sleeve that was bought before it took effect
        acts = actions[actions["effective"] > pd.Timestamp(rec["selected"])]
        kept = rename(rec["names"], acts)
        out[j] = kept
        for a in acts.itertuples():
            if a.old in rec["names"]:
                lines.append(f"sleeve {j}: {a.old} became {a.new} on {a.effective:%Y-%m-%d}")
        gone, came = sorted(set(kept) - set(names)), sorted(set(names) - set(kept))
        if gone or came:
            msg = (f"sleeve {j}: a rebuild from today's prices has {', '.join(came) or 'nothing'} "
                   f"where {', '.join(gone) or 'nothing'} was bought; the record is kept")
            lines.append(msg)
            if len(came) > sum(g in set(acts["new"]) for g in gone):
                odd.append(msg)
    return out, lines, odd
