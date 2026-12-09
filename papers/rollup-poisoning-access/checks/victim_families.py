"""Address families around payout-confirmed successes (plan section 2b, steps 1 and 2).

Purpose
-------
`lookahead_matching.py` found that most confirmed successes match the lookalike L only to
counterparties the victim V first dealt with after the poisoning. One case read by hand showed a
FAMILY of addresses sharing L's displayed prefix and suffix that exchange value with V in both
directions. This script measures that for every success pair.

Definitions (fixed here, before any count was seen):
  key(a)          the displayed form of an address: its first 4 and last 4 hex characters
                  (the 4/4 operating point of the detector).
  family(V, L)    every address X != V that appears in a Transfer log with V (any token, any value,
                  either direction, whole history) and has key(X) == key(L). It contains L, and
                  every matched counterparty C.
  t0              the poisoning timestamp of the pair's first payout (as in lookahead_matching).
Pair classes (mechanical, in this order):
  prior_contact     some member X != L had a NON-ZERO transfer with V strictly before t0: V knew
                    an address with L's displayed form before it was poisoned. Consistent with the
                    attack model.
  family_two_way    not prior_contact, and some member X != L sent NON-ZERO value TO V at any time:
                    V has a two-way relationship with a set of addresses of that form, which points
                    to a counterparty using vanity addresses rather than to an impersonation.
  no_prior_one_way  neither.
  self_pair         V == L (found on 28 Nov: the success set contains addresses paying
                    themselves); checked first, before the classes above.
Flags reported beside the class: L_returns (L sent non-zero value to V at any time), zero_to_member
(V is the logged sender of a zero-value transfer to a member other than L), family_size.

The corpus holds Transfer logs only. Native-ETH transfers are invisible, so `no_prior_one_way` does
not prove the absence of an earlier relationship. None of the classes is a verdict on intent.

Inputs (read-only): results/lookahead_<chain>_pairs.csv of this tree; main checkout
results/<chain>_payouts_direct.csv and the corpus; this worktree's analysis/config (registry,
decimals). Outputs (this tree): results/victim_logs_<chain>.parquet (every ERC-20-width Transfer log
touching a success victim), results/families_<chain>_pairs.csv, results/families_<chain>.json,
results/families_<chain>_sample.md (timelines of a seeded random sample per class).

Failure modes: raises on a missing input, on a success pair whose family does not contain L, and on
a stablecoin payout whose token has no recorded decimals.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, ROOT_RESULTS, STACK_RESULTS  # noqa: E402
from paths import corpus_glob  # noqa: E402

ZERO_DATA = "0x" + "0" * 64
ERC20_DATA_HEXLEN = 66
TOPIC_PAD = "0x" + "0" * 24
COLUMNS = ["address", "data", "topic1", "topic2", "transaction_hash", "log_index",
           "block_number"]
STABLE_SYMBOLS = {"USDC", "USDC.E", "USDT", "USDT0", "DAI", "USDBC"}
SAMPLE_PER_CLASS = 10
SEED = 20261128


# ----------------------------------------------------------------------------- pure logic
def key(a: str) -> tuple[str, str]:
    """Displayed form at the 4/4 operating point: first 4 and last 4 hex characters."""
    h = a.lower()[2:]
    return h[:4], h[-4:]


def pair_metrics(v: str, lk: str, t0: int, logs: pd.DataFrame) -> dict:
    """Family metrics of one success pair from the victim's logs.

    logs: rows touching v with columns sender, receiver, is_zero, ts.
    """
    if v == lk:
        # The success set contains pairs whose victim IS the lookalike (an address paying itself
        # after a zero-value self-transfer). They are a defect of the label, reported as a class.
        return {"victim": v, "lookalike": lk, "t0": int(t0), "family_size": 0,
                "class": "self_pair", "L_returns": False, "zero_to_member": False,
                "members_with_inflow": 0}
    other = logs["receiver"].where(logs["sender"] == v, logs["sender"])
    k = key(lk)
    fam_mask = other.map(lambda x: x != v and key(x) == k)
    fam = logs[fam_mask].assign(member=other[fam_mask])
    members = set(fam["member"])
    if lk not in members:
        raise ValueError(f"family of ({v}, {lk}) does not contain the lookalike")
    rest = fam[fam["member"] != lk]
    nz = rest[~rest["is_zero"]]
    prior = bool((nz["ts"] < t0).any())
    inflow = bool(((nz["sender"] != v)).any())
    l_rows = fam[fam["member"] == lk]
    l_returns = bool(((l_rows["sender"] == lk) & ~l_rows["is_zero"]).any())
    zero_to_member = bool(((rest["sender"] == v) & rest["is_zero"]).any())
    cls = "prior_contact" if prior else ("family_two_way" if inflow else "no_prior_one_way")
    return {"victim": v, "lookalike": lk, "t0": int(t0), "family_size": len(members),
            "class": cls, "L_returns": l_returns, "zero_to_member": zero_to_member,
            "members_with_inflow": int(nz.loc[nz["sender"] != v, "member"].nunique())}


# ----------------------------------------------------------------------------- corpus scan
def _scan_chunk(args) -> pd.DataFrame | None:
    chunk_dir, padded, legit = args
    cd = Path(chunk_dir)
    vpad = pa.array(sorted(padded))
    hits = []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(columns=COLUMNS,
                                                             batch_size=2_000_000):
        m = pc.or_(pc.is_in(b.column("topic1"), value_set=vpad),
                   pc.is_in(b.column("topic2"), value_set=vpad))
        m = pc.and_(m, pc.equal(pc.utf8_length(b.column("data")), ERC20_DATA_HEXLEN))
        s = b.filter(pc.fill_null(m, False))
        if s.num_rows:
            hits.append(s.to_pandas())
    if not hits:
        return None
    df = pd.concat(hits, ignore_index=True)
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    ts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x))
    bmap = dict(zip(bl["number"], ts))
    out = pd.DataFrame({
        "sender": "0x" + df["topic1"].str[-40:], "receiver": "0x" + df["topic2"].str[-40:],
        "token": df["address"], "value_hex": df["data"], "is_zero": df["data"] == ZERO_DATA,
        "tx_hash": df["transaction_hash"], "log_index": df["log_index"].astype("int64"),
        "block_number": df["block_number"].astype("int64"),
        "ts": df["block_number"].map(bmap).astype("int64"),
    })
    out["is_registry"] = out["token"].isin(legit)
    return out


def scan_victim_logs(chain: str, victims: set[str], legit: set[str], workers: int) -> pd.DataFrame:
    chunks = [c for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    padded = {TOPIC_PAD + v[2:] for v in victims}
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(_scan_chunk, [(str(c), padded, legit) for c in chunks]), 1):
            if part is not None:
                parts.append(part)
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    return pd.concat(parts, ignore_index=True).sort_values(["block_number", "log_index"])


# ----------------------------------------------------------------------------- driver
def stable_usd(chain: str) -> pd.DataFrame:
    """Stablecoin floor per success pair, at the $1 peg, from payouts_direct.csv."""
    reg = json.loads((ANALYSIS / "config" / "tokens.json").read_text())["chains"][chain]
    dec = json.loads((ANALYSIS / "config" / "token_decimals.json").read_text())[chain]
    sym = {k.lower(): str(v.get("symbol", "")).upper() for k, v in reg.items()}
    pay = pd.read_csv(ROOT_RESULTS / f"{chain}_payouts_direct.csv")
    pay["sym"] = pay["token"].str.lower().map(sym)
    st = pay[pay["sym"].isin(STABLE_SYMBOLS)].copy()

    def decimals(t: str) -> int:
        d = dec.get(t) if t in dec else dec.get(t.lower())
        d = d.get("decimals") if isinstance(d, dict) else d
        if d is None:
            raise ValueError(f"no decimals for stablecoin {t} on {chain}")
        return int(d)

    st["usd"] = [v / 10 ** decimals(t) for v, t in zip(st["value"], st["token"])]
    return st.groupby(["victim", "lookalike"], as_index=False)["usd"].sum()


def timeline(v: str, lk: str, t0: int, logs: pd.DataFrame, window_s: int = 86_400) -> str:
    w = logs[(logs["ts"] >= t0 - window_s) & (logs["ts"] <= t0 + window_s)]
    k = key(lk)

    def lab(a: str) -> str:
        if a == v:
            return "V"
        if a == lk:
            return "L"
        return ("F:" if key(a) == k else "") + a[:8] + ".." + a[-4:]

    lines = [f"V {v}  L {lk}  t0 {t0}", "| dt (s) | from | to | value | token | registry |",
             "|---|---|---|---|---|---|"]
    for r in w.itertuples(index=False):
        lines.append(f"| {r.ts - t0} | {lab(r.sender)} | {lab(r.receiver)} | "
                     f"{'zero' if r.is_zero else 'non-zero'} | {r.token[:8]}.. | {r.is_registry} |")
    return "\n".join(lines)


def run(chain: str, workers: int) -> dict:
    sys.path.insert(0, str(ANALYSIS))
    from src import registry
    pairs = pd.read_csv(STACK_RESULTS / f"lookahead_{chain}_pairs.csv")
    legit = {"0x" + a for a in registry.load_token_registry(chain).legit_addresses}
    logs = scan_victim_logs(chain, set(pairs["victim"]), legit, workers)
    logs.to_parquet(STACK_RESULTS / f"victim_logs_{chain}.parquet", index=False)
    logs = logs.reset_index(drop=True)
    touching = defaultdict(list)
    for idx, (s, r) in enumerate(zip(logs["sender"].to_numpy(), logs["receiver"].to_numpy())):
        touching[s].append(idx)
        touching[r].append(idx)
    rows = []
    for v, lk, t0, status in pairs[["victim", "lookalike", "t0", "status"]].itertuples(index=False):
        m = pair_metrics(v, lk, int(t0), logs.iloc[touching[v]])
        m["lookahead_status"] = status
        rows.append(m)
    res = pd.DataFrame(rows).merge(stable_usd(chain), on=["victim", "lookalike"], how="left")
    res["usd"] = res["usd"].fillna(0.0)
    res.to_csv(STACK_RESULTS / f"families_{chain}_pairs.csv", index=False)
    summary = {"chain": chain, "success_pairs": int(len(res)), "victim_log_rows": int(len(logs)),
               "by_class": {}, "by_class_and_lookahead": {}}
    for c, g in res.groupby("class"):
        summary["by_class"][c] = {"pairs": int(len(g)), "stable_usd": round(float(g["usd"].sum()), 2),
                                  "L_returns": int(g["L_returns"].sum()),
                                  "zero_to_member": int(g["zero_to_member"].sum()),
                                  "family_size_median": float(g["family_size"].median())}
    for (c, s), g in res.groupby(["class", "lookahead_status"]):
        summary["by_class_and_lookahead"][f"{c}|{s}"] = int(len(g))
    summary["stable_usd_total"] = round(float(res["usd"].sum()), 2)
    (STACK_RESULTS / f"families_{chain}.json").write_text(json.dumps(summary, indent=2) + "\n")
    rng = random.Random(SEED)
    md = [f"# Timelines of a random sample of success pairs, {chain}",
          f"Seed {SEED}, {SAMPLE_PER_CLASS} per class, window +-1 day around t0. "
          "F: marks a family member (same displayed form as L).", ""]
    for c, g in res.groupby("class"):
        idx = sorted(g.index)
        pick = rng.sample(idx, min(SAMPLE_PER_CLASS, len(idx)))
        md.append(f"## {c} ({len(g)} pairs)")
        for i in pick:
            r = res.loc[i]
            md.append(f"\n### usd {r['usd']:.2f}, family {r['family_size']}, "
                      f"L_returns {r['L_returns']}, zero_to_member {r['zero_to_member']}")
            md.append(timeline(r["victim"], r["lookalike"], int(r["t0"]),
                               logs.iloc[touching[r["victim"]]]))
        md.append("")
    (STACK_RESULTS / f"families_{chain}_sample.md").write_text("\n".join(md) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for c in a.chains:
        print(json.dumps(run(c, a.workers)))


if __name__ == "__main__":
    main()
