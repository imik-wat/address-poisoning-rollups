"""Read a pinned daily ETH/USD series from an on-disk snapshot, with loud staleness and gap guards.

Why a snapshot rather than a live API
------------------------------------
Every USD figure in the paper is a function of this series, so it must be reproducible: an analysis
that re-queries a price API gives a different answer next week and cannot be audited. The snapshot
is fetched once by ``papers/operator-economics/scripts/fetch_prices.py``, hashed into a manifest,
and read here. Nothing in the analysis path touches the network.

Why one series suffices
-----------------------
All five rollups in this corpus and Ethereum mainnet charge gas in **ETH**, so a single ETH/USD
series converts every chain's fees. That removes a whole class of cross-chain price confound that
would exist if any of them had a native gas token.

Primary vs cross-check
----------------------
Coinbase ``ETH-USD`` is the primary series: it is a true USD pair. Binance ``ETHUSDT`` is kept as an
independent cross-check, and the deviation between them is reported rather than assumed away --
USDT is not USD, and the peg has moved. ``max_deviation`` exists so a reader can see the size of
that assumption instead of taking it on trust.

Failure modes (all loud)
------------------------
- A missing day inside the covered range raises. Forward-filling a gap would invent a price on a
  day whose fees are real, and the error would sit inside a monthly average without a trace.
- A series that ends before the last month being analysed raises (staleness): silently converting
  recent fees at an old price would bias exactly the post-break period.
- A non-positive price raises.
- An absent or unreadable snapshot raises. It is never treated as "no prices", which would make
  every USD figure zero.

Complexity: O(days) load, O(1) lookup.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

USD_MIN = 1e-6          # a non-positive or absurd price is a parse fault, not a market event
USD_MAX = 1e7


class PriceSeries:
    """A daily close series with explicit coverage, and no interpolation anywhere.

    Lookups are by UTC date. Fees are attributed to the day their block was mined, so a daily
    close is the natural resolution: intraday precision would be spurious given that the quantity
    being converted is itself aggregated to chain-months.
    """

    def __init__(self, closes: dict[str, float], source: str, meta: dict | None = None):
        if not closes:
            raise ValueError("empty price series; refusing to value fees at no price")
        bad = {d: v for d, v in closes.items() if not (USD_MIN < v < USD_MAX)}
        if bad:
            raise ValueError(f"implausible price(s) in {source}: {dict(list(bad.items())[:3])}")
        self.closes = closes
        self.source = source
        self.meta = meta or {}
        self.first = min(closes)
        self.last = max(closes)
        self._assert_contiguous()

    def _assert_contiguous(self) -> None:
        d0 = dt.date.fromisoformat(self.first)
        d1 = dt.date.fromisoformat(self.last)
        expected = (d1 - d0).days + 1
        if len(self.closes) != expected:
            have = set(self.closes)
            missing = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(expected)]
            gaps = [d for d in missing if d not in have]
            raise ValueError(
                f"{self.source}: {len(gaps)} missing day(s) between {self.first} and {self.last} "
                f"(e.g. {gaps[:5]}). A forward-filled price would be invented on a day whose fees "
                f"are real.")

    def usd(self, day: str) -> float:
        """Close for a UTC date (YYYY-MM-DD). Raises outside the covered range."""
        try:
            return self.closes[day]
        except KeyError:
            raise KeyError(f"{self.source}: no price for {day}; covered range is "
                           f"{self.first}..{self.last}") from None

    def month_mean(self, month: str) -> float:
        """Mean close over a calendar month (YYYY-MM). Raises if the month is not fully covered."""
        days = [d for d in self.closes if d.startswith(month)]
        if not days:
            raise KeyError(f"{self.source}: no prices in {month}")
        y, m = (int(x) for x in month.split("-"))
        nxt = dt.date(y + (m == 12), 1 if m == 12 else m + 1, 1)
        n_expected = (nxt - dt.date(y, m, 1)).days
        if len(days) != n_expected:
            raise ValueError(f"{self.source}: {month} covered on {len(days)} of {n_expected} days; "
                             f"a partial month would bias the monthly mean")
        return sum(self.closes[d] for d in days) / len(days)

    def require_covers(self, last_month: str) -> None:
        """Staleness guard: the series must reach the last month being analysed."""
        if self.last[:7] < last_month:
            raise ValueError(
                f"{self.source}: price series ends {self.last}, before the last analysed month "
                f"{last_month}. Converting recent fees at an old price would bias the post-break "
                f"period specifically.")


def load_series(csv_path: str | Path, source: str | None = None) -> PriceSeries:
    """Load a two-column (date, close_usd) snapshot CSV."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"{p} absent; run fetch_prices.py. An absent snapshot must never "
                                f"be read as 'no prices', which would zero every USD figure.")
    closes: dict[str, float] = {}
    with p.open() as fh:
        for row in csv.DictReader(fh):
            closes[row["date"]] = float(row["close_usd"])
    return PriceSeries(closes, source or p.name)


def load_snapshot(prices_dir: str | Path) -> tuple[PriceSeries, dict]:
    """Load the primary series plus the manifest that records its provenance and cross-check."""
    d = Path(prices_dir)
    man_path = d / "manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"{man_path} absent; the snapshot's provenance is unrecorded")
    manifest = json.loads(man_path.read_text())
    series = load_series(d / manifest["primary"]["file"], manifest["primary"]["source"])
    return series, manifest
