"""Transaction-level evidence for payout-confirmed successes (plan WP2, register B3).

Purpose
-------
The confirmed successes rest on Transfer LOGS only. A log's `from` is written by the emitting
contract, and the account that signed the transaction is not in the log, so a victim paying a
lookalike, an attacker sweeping an approval, a contract wallet's batch, and an attacker funding its
own address all look alike. This script collects, for every success pair (V, L):

  step `logs`: every registry-token Transfer log between V and L, in both directions:
      V -> L zero-value   (the zero-type poisoning rows)
      V -> L non-zero     (the payouts)
      L -> V non-zero     (any return of funds)
    written to results/success_logs_<chain>.csv (tx hash, block, timestamp, token, raw value, kind);
  step `tx`: the transactions behind those logs from HyperSync (sender, target, method selector,
    nonce, status), written to results/success_txs_<chain>.parquet.

Classification of what the evidence shows is a separate, tested step (to be written once the
fields are in hand); this script only collects, and never drops a pair silently.

Inputs (read-only, main checkout): results/<chain>_success_pairs_direct.csv, the corpus, the
registry of this worktree, HYPERSYNC_BEARER_TOKEN from the main checkout's .env (never printed).
Complexity: `logs` is one pass over the chain's logs filtered on the topic columns; `tx` is one
paginated hash query per chain (HyperSync quota: 15 requests a minute).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, MAIN, ROOT_RESULTS, STACK_RESULTS  # noqa: E402

sys.path.insert(0, str(ANALYSIS))
from src import registry  # noqa: E402
from paths import corpus_glob  # noqa: E402

ZERO_DATA = "0x" + "0" * 64
ERC20_DATA_HEXLEN = 66
TOPIC_PAD = "0x" + "0" * 24
COLUMNS = ["address", "data", "topic1", "topic2", "transaction_hash", "log_index",
           "block_number"]


def pad(a: str) -> str:
    return TOPIC_PAD + a[2:]


def kind_of(sender: str, receiver: str, is_zero: bool, pairs: set[tuple[str, str]]) -> str | None:
    """Kind of a log between the two members of a success pair, or None if it is not one."""
    if (sender, receiver) in pairs:
        return "poison_zero" if is_zero else "payout"
    if (receiver, sender) in pairs and not is_zero:
        return "return"
    return None


def _scan_chunk(args) -> list[tuple]:
    chunk_dir, padded, legit, pairs = args
    cd = Path(chunk_dir)
    pset = pa.array(sorted(padded))
    lset = pa.array(sorted(legit))
    hits = []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(columns=COLUMNS,
                                                             batch_size=2_000_000):
        m = pc.and_(pc.is_in(b.column("topic1"), value_set=pset),
                    pc.is_in(b.column("topic2"), value_set=pset))
        m = pc.and_(m, pc.is_in(b.column("address"), value_set=lset))
        m = pc.and_(m, pc.equal(pc.utf8_length(b.column("data")), ERC20_DATA_HEXLEN))
        s = b.filter(pc.fill_null(m, False))
        if s.num_rows:
            hits.append(s.to_pandas())
    if not hits:
        return []
    df = pd.concat(hits, ignore_index=True)
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    ts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x))
    bmap = dict(zip(bl["number"], ts))
    rows = []
    for tok, data, t1, t2, txh, li, bn in df[COLUMNS].itertuples(index=False):
        s, r = "0x" + t1[-40:], "0x" + t2[-40:]
        k = kind_of(s, r, data == ZERO_DATA, pairs)
        if k is not None:
            rows.append((s, r, tok, data, txh, int(li), int(bn), int(bmap[bn]), k))
    return rows


def step_logs(chain: str, workers: int) -> dict:
    succ = pd.read_csv(ROOT_RESULTS / f"{chain}_success_pairs_direct.csv", dtype=str)
    pairs = set(zip(succ["victim"], succ["lookalike"]))
    padded = {pad(a) for p in pairs for a in p}
    legit = {"0x" + a for a in registry.load_token_registry(chain).legit_addresses}
    chunks = [c for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(_scan_chunk, [(str(c), padded, legit, pairs)
                                                      for c in chunks]), 1):
            rows.extend(part)
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows, columns=["sender", "receiver", "token", "data", "tx_hash",
                                     "log_index", "block_number", "ts", "kind"])
    df = df.sort_values(["block_number", "log_index"]).reset_index(drop=True)
    STACK_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(STACK_RESULTS / f"success_logs_{chain}.csv", index=False)
    with_payout = {(s, r) for s, r, k in zip(df.sender, df.receiver, df.kind) if k == "payout"}
    missing = pairs - with_payout
    summary = {"chain": chain, "success_pairs": len(pairs), "logs": int(len(df)),
               "by_kind": {k: int(v) for k, v in df["kind"].value_counts().sort_index().items()},
               "pairs_without_payout_log": len(missing),
               "pairs_with_return": int(df.loc[df.kind == "return", ["receiver", "sender"]]
                                        .drop_duplicates().shape[0])}
    if missing:
        summary["example_missing"] = sorted(missing)[:5]
    return summary


def load_env_token() -> None:
    """Put HYPERSYNC_BEARER_TOKEN into the environment from the main checkout's .env."""
    if os.environ.get("HYPERSYNC_BEARER_TOKEN"):
        return
    for line in (MAIN / ".env").read_text().splitlines():
        if line.startswith("HYPERSYNC_BEARER_TOKEN="):
            os.environ["HYPERSYNC_BEARER_TOKEN"] = line.split("=", 1)[1].strip().strip('"')
            return
    raise RuntimeError("HYPERSYNC_BEARER_TOKEN not found in .env")


def step_tx(chain: str) -> dict:
    load_env_token()
    from src import fetch_hypersync_tx as ftx
    from hypersync import TransactionField as F
    logs = pd.read_csv(STACK_RESULTS / f"success_logs_{chain}.csv")
    hashes = sorted(set(logs["tx_hash"]))
    lo, hi = int(logs["block_number"].min()), int(logs["block_number"].max()) + 1
    fields = [F.HASH, F.BLOCK_NUMBER, F.FROM, F.TO, F.SIGHASH, F.NONCE, F.STATUS, F.VALUE]
    res = ftx.query_transactions_verified(chain, ftx.hash_selections(hashes),
                                          require_fields=["from", "to"], from_block=lo,
                                          to_block=hi, fields=fields)
    table = res["table"]
    pq.write_table(table, STACK_RESULTS / f"success_txs_{chain}.parquet")
    return tx_summary(chain, hashes, table, res.get("field_coverage"), res.get("rounds"))


def hex_of(x) -> str:
    """Lower-case 0x hex of a hash stored as bytes (HyperSync) or as a string (CSV)."""
    return "0x" + bytes(x).hex() if isinstance(x, (bytes, bytearray)) else str(x).lower()


def tx_summary(chain: str, hashes, table, coverage=None, rounds=None) -> dict:
    """Count requested hashes absent from the fetched table, comparing normalised hex strings."""
    want = {hex_of(h) for h in hashes}
    got = {hex_of(h) for h in table.column("hash").to_pylist()} if table.num_rows else set()
    out = {"chain": chain, "hashes": len(want), "returned": len(got & want),
           "missing": len(want - got), "unrequested": len(got - want),
           "field_coverage": coverage, "rounds": rounds}
    if out["missing"]:
        out["example_missing"] = sorted(want - got)[:5]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["logs", "tx"])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for c in a.chains:
        out = step_logs(c, a.workers) if a.step == "logs" else step_tx(c)
        (STACK_RESULTS / f"success_{a.step}_{c}.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out))


if __name__ == "__main__":
    main()
