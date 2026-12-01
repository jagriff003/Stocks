"""
Full refresh of the sector/industry labels behind the Track J sector cap.

The live runner keeps the labels current on its own: every run fetches any
pool name with no label and re-fetches up to 60 of the stalest (see
`momentum/sectors.py`).  This script is the full sweep, for two occasions:

  - after a POOL REBUILD (`scripts/build_random_pool.py`), so the first live
    run on the new pool is not spending its time on hundreds of lookups;
  - QUARTERLY, with `--max-age-days 0`, to re-check every label at once.

Writes `sector_labels.csv` (symbol, sector, industry, fetched).  Any change of
sector or industry is appended to `sector_changes.csv` and printed.  A failed
lookup never erases a label.

The labels are TODAY's.  In a backtest they are applied to history, which is a
known caveat (FINDINGS); the live runner's point-in-time snapshots in
`snapshots/sectors/` are what will eventually remove it.

Run:  python scripts/fetch_industries.py                  # new + older than 90d
      python scripts/fetch_industries.py --max-age-days 0 # every label
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from momentum.sectors import LABELS_FILE, refresh  # noqa: E402

POOL_FILE = REPO_ROOT / "random_pool.csv"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--max-age-days", type=int, default=90,
                   help="re-fetch labels older than this; 0 = every label")
    p.add_argument("--sleep", type=float, default=0.25)
    args = p.parse_args()

    import warnings
    warnings.filterwarnings("ignore")

    pool = pd.read_csv(POOL_FILE)["symbol"].dropna().astype(str).tolist()
    print(f"{len(pool)} pool names; refreshing labels older than "
          f"{args.max_age_days} days, and any missing")
    rep = refresh(pool, date.today(), max_age_days=args.max_age_days,
                  limit=None, sleep=args.sleep)
    for line in rep.lines(args.max_age_days):
        print(line)
    print(f"-> {LABELS_FILE}")
    return 1 if rep.still_missing and len(rep.still_missing) > 0.02 * len(pool) else 0


if __name__ == "__main__":
    sys.exit(main())
