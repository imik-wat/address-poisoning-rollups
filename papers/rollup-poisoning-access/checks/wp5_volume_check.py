"""WP5 amendment 1: is stablecoin dollar volume (U) a usable exposure denominator?

Purpose: in a fixed sample of each chain's corpus, measure the share of U carried by transfers of
at least $1M and by round trips (a transfer whose exact reverse, same token, amount and swapped
parties, is in the same transaction, as a flash loan and its repayment are). The sample is the two
middle row groups of three chunks per chain, chosen by position only (the chunks at one half and
three quarters of the chain's chunk list, and the last chunk), not by content.

Inputs: the corpus (logs.parquet of the chosen chunks), the registry stablecoins of wp5_exposure.
Output: results/wp5_volume_check.json. Side effects: none besides the output.
Failure modes: raises on a chunk without stablecoin logs in its sampled row groups.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp5_exposure as w  # noqa: E402
from paths import corpus_glob  # noqa: E402

D = w.D
OUT = HERE.parent / "results" / "wp5_volume_check.json"
CHAINS = ("arbitrum-one", "optimism", "base")
ROW_GROUPS = 2
LARGE_USD = 1_000_000
ZERO = "0x" + "0" * 64


def round_trip_mask(d: pd.DataFrame) -> pd.Series:
    """True for a transfer whose reverse (same tx, token, amount; from and to swapped) exists."""
    key = ["transaction_hash", "address", "data", "f", "t"]
    rev = d[key].rename(columns={"f": "t", "t": "f"}).drop_duplicates().assign(_r=1)
    m = d[key].merge(rev, on=key, how="left")
    return pd.Series(m["_r"].notna().to_numpy(), index=d.index)


def shares(d: pd.DataFrame) -> dict:
    """U, and the shares of U in round trips and in transfers of at least LARGE_USD."""
    if d.empty:
        raise ValueError("no stablecoin log in the sample")
    u = d["u"].sum()
    rt = round_trip_mask(d)
    return {"logs": int(len(d)), "U_usd": round(float(u), 2),
            "round_trip_share_of_U": float(d.loc[rt, "u"].sum() / u),
            "large_share_of_U": float(d.loc[d["u"] >= LARGE_USD, "u"].sum() / u)}


def sample_chunk(chunk: Path, st: dict[str, int]) -> dict:
    pf = pq.ParquetFile(chunk / "logs.parquet")
    n = pf.num_row_groups
    rgs = list(range(n // 2, min(n, n // 2 + ROW_GROUPS)))
    t = pf.read_row_groups(rgs, columns=["address", "data", "topic1", "topic2", "transaction_hash"])
    addr, data = pc.utf8_lower(t.column("address")), pc.utf8_lower(t.column("data"))
    m = pc.and_(pc.is_in(addr, value_set=pa.array(list(st))),
                pc.and_(pc.equal(pc.utf8_length(data), 66), pc.not_equal(data, ZERO)))
    d = t.filter(pc.fill_null(m, False)).to_pandas()
    d["address"], d["data"] = d["address"].str.lower(), d["data"].str.lower()
    d["f"], d["t"] = d["topic1"].str.lower().str[-40:], d["topic2"].str.lower().str[-40:]
    d["u"] = [int(x, 16) / 10 ** st[a] for x, a in zip(d["data"], d["address"])]
    return {"chunk": chunk.name, "row_groups": [rgs[0], rgs[-1]], "of": n, **shares(d)}


def positions(n: int) -> list[int]:
    """Chunk positions sampled from a list of n chunks: n//2, 3n//4 and n-1, without repeats."""
    if n < 1:
        raise ValueError("no chunk")
    return sorted({n // 2, (3 * n) // 4, n - 1})


def main() -> int:
    res = {"design": "docs/WP5_DESIGN.md (amendment 1)", "row_groups_per_chunk": ROW_GROUPS,
           "large_usd": LARGE_USD, "chains": {}}
    for c in CHAINS:
        st = w.stable_tokens(c)
        cs = sorted(corpus_glob(D.CORPUS, c), key=lambda x: int(x.name.split("_")[1]))
        res["chains"][c] = [sample_chunk(cs[i], st) for i in positions(len(cs))]
        for r in res["chains"][c]:
            print(c, r["chunk"], f"U ${r['U_usd'] / 1e9:,.2f}B round trips "
                  f"{r['round_trip_share_of_U']:.3f} large {r['large_share_of_U']:.3f}")
    allr = [r for v in res["chains"].values() for r in v]
    res["range"] = {k: [min(r[k] for r in allr), max(r[k] for r in allr)]
                    for k in ("round_trip_share_of_U", "large_share_of_U")}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(HERE.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
