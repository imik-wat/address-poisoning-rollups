"""Who signed the zero-value transfer and the payout of each confirmed success (plan 2b, step 3).

Purpose
-------
A zero-type poisoning transfer is emitted by the ATTACKER (a `transferFrom` of zero tokens from the
victim's address, usually through a batching contract), so the transaction's sender is not the
victim. If the zero-value transfer that precedes a "payout" was signed by the victim itself, it is
the victim's own action (a zero-amount test, or a wallet's), not a poisoning, and the pair is not a
deception by the label's own logic.

For every success pair (V, L) this reads the pair's Transfer logs (success_logs_<chain>.csv) and
their transactions (success_txs_<chain>.parquet) and records, for the zero-value log(s) at t0 and
for the first payout:
  zero_signer       'victim' if tx.from == V, 'lookalike' if tx.from == L, else 'other'
  zero_method       'transfer' (0xa9059cbb), 'transferFrom' (0x23b872dd), else 'other'
  zero_to_is_token  tx.to equals the token contract of the log (a direct token call)
  payout_signer     as zero_signer, for the earliest payout log
Joined with the family class of victim_families.py and the stablecoin floor.

Outputs: results/signers_<chain>_pairs.csv, results/signers_<chain>.json.
Failure modes: raises if a log's transaction is missing from the fetched set (a fetch gap must not
read as "other"), or if a pair has no payout log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402

TRANSFER = "0xa9059cbb"
TRANSFER_FROM = "0x23b872dd"


def norm(x) -> str:
    if isinstance(x, (bytes, bytearray)):
        return "0x" + x.hex()
    return str(x).lower()


def signer(tx_from: str, v: str, lk: str) -> str:
    return "victim" if tx_from == v else ("lookalike" if tx_from == lk else "other")


def method(sighash: str) -> str:
    return {TRANSFER: "transfer", TRANSFER_FROM: "transferFrom"}.get(sighash, "other")


def classify_pair(v: str, lk: str, t0: int, logs: pd.DataFrame, txs: dict) -> dict:
    """logs: the pair's rows (kind, ts, tx_hash, token). txs: hash -> {from, to, sighash}."""
    def tx(h):
        if h not in txs:
            raise KeyError(f"transaction {h} missing from the fetched set")
        return txs[h]
    zero = logs[(logs["kind"] == "poison_zero") & (logs["ts"] == t0)]
    pay = logs[logs["kind"] == "payout"].sort_values("ts")
    if pay.empty:
        raise ValueError(f"pair ({v}, {lk}) has no payout log")
    p = tx(pay["tx_hash"].iloc[0])
    out = {"victim": v, "lookalike": lk, "payout_signer": signer(p["from"], v, lk),
           "n_zero_at_t0": int(len(zero))}
    if len(zero):
        z = zero.iloc[0]
        zt = tx(z["tx_hash"])
        out.update(zero_signer=signer(zt["from"], v, lk), zero_method=method(zt["sighash"]),
                   zero_to_is_token=zt["to"] == z["token"],
                   zero_same_tx_as_payout=z["tx_hash"] == pay["tx_hash"].iloc[0])
    else:
        out.update(zero_signer="no_zero_log_at_t0", zero_method="", zero_to_is_token=False,
                   zero_same_tx_as_payout=False)
    return out


def run(chain: str) -> dict:
    logs = pd.read_csv(STACK_RESULTS / f"success_logs_{chain}.csv")
    tt = pq.read_table(STACK_RESULTS / f"success_txs_{chain}.parquet").to_pandas()
    txs = {norm(h): {"from": norm(f), "to": norm(t) if t is not None else "",
                     "sighash": norm(s) if s is not None else ""}
           for h, f, t, s in zip(tt["hash"], tt["from"], tt["to"], tt["sighash"])}
    logs["tx_hash"] = logs["tx_hash"].str.lower()
    fam = pd.read_csv(STACK_RESULTS / f"families_{chain}_pairs.csv")
    rows = []
    groups = {k: g for k, g in logs.groupby(
        logs.apply(lambda r: (r["sender"], r["receiver"]) if r["kind"] != "return"
                   else (r["receiver"], r["sender"]), axis=1))}
    for v, lk, t0, cls, usd in fam[["victim", "lookalike", "t0", "class", "usd"]].itertuples(index=False):
        g = groups.get((v, lk))
        if g is None:
            raise ValueError(f"no logs for pair ({v}, {lk})")
        r = classify_pair(v, lk, int(t0), g, txs)
        r.update({"class": cls, "usd": usd})
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(STACK_RESULTS / f"signers_{chain}_pairs.csv", index=False)
    tab = res.groupby(["class", "zero_signer"]).agg(pairs=("victim", "size"), usd=("usd", "sum"))
    summary = {"chain": chain, "pairs": int(len(res)),
               "by_class_and_zero_signer": {f"{c}|{s}": {"pairs": int(r.pairs), "usd": round(float(r.usd), 2)}
                                            for (c, s), r in tab.iterrows()},
               "payout_signer": {k: int(v) for k, v in res["payout_signer"].value_counts().items()},
               "zero_method": {k: int(v) for k, v in res["zero_method"].value_counts().items()}}
    (STACK_RESULTS / f"signers_{chain}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chains", nargs="+")
    for c in ap.parse_args().chains:
        print(json.dumps(run(c)))


if __name__ == "__main__":
    main()
