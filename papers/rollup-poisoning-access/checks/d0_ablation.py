"""The 2x2 ablation of the two checks that separate label D0 from label D2.

Purpose
-------
D0 takes the earliest zero-value V->L log as the poison. D1 adds the time-respecting match (some
address X != L of L's displayed form exchanged a non-zero registry-token transfer with V before
the log). D2 adds to D1 the sender check (the log's transaction was not sent by V) and V != L.
The fourth cell of the 2x2 design, the sender check without the time-respecting match, was not
reported. This script labels every step-4 pair under all four cells with the same function
(relabel_time_respecting.label_pair) and the same window, reproduces the three published cells
exactly (it raises otherwise), and adds the fourth:

  S   poison = earliest zero-value V->L log whose transaction V did not send; V != L.

Exactness: every cell puts its poison at or after the first zero-value log, so every success of
any cell is a step-4 pair (relabel_time_respecting, stage prefilter). The successes and their
stablecoin loss are therefore complete. Attempts are not: a step-4 pair has a later payment by
construction, so the attempt counts here cover only pairs with some payment after the first
zero-value log, and are not reported as label totals.

Inputs (committed): results/relabel_<chain>_{pairs,logs,anymatch,labels}.csv and
relabel_<chain>_txs.parquet. Output: results/d0_ablation.json.
Failure modes: raises if a transaction of a zero-value log is missing, if a pair has no logs,
or if the recomputed D0, D1 or D2 classes, poisons or loss differ from relabel_<chain>_labels.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402
import relabel_time_respecting as rt  # noqa: E402
import success_transactions as st  # noqa: E402

CHAINS = ("arbitrum-one", "optimism", "base")
SUCCESS = "poisoning_success"
# cell name -> (time-respecting match, sender check)
CELLS = {"d0": (False, False), "d1": (True, False), "s": (False, True), "d2": (True, True)}
OUT = STACK_RESULTS / "d0_ablation.json"


# ----------------------------------------------------------------------------- pure logic
def label_cell(zeros: list[tuple[int, bool]], out_ts: list[int], back_ts: list[int],
               c_any: float | None, time_respecting: bool, sender_check: bool,
               self_pair: bool) -> dict:
    """One pair under one cell. c_any: first time V met an address of L's form other than L
    (None if never). The sender check also drops V == L, as D2 does."""
    c = c_any if time_respecting else rt.NEG_INF
    r = rt.label_pair(zeros, out_ts, back_ts, c, sender_check)
    if sender_check and self_pair and r["class"] == SUCCESS:
        r = {**r, "class": "self_pair"}
    return r


def loss_of(g: pd.DataFrame, r: dict) -> float:
    """Stablecoin payments (column usd) within the window after the cell's poison."""
    if r["class"] != SUCCESS:
        return 0.0
    p = g[(g["kind"] == "payout") & (g["ts"] > r["poison_ts"])
          & (g["ts"] <= r["poison_ts"] + rt.WINDOW_S)]
    return float(p["usd"].sum())


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for cell in CELLS:
        s = df[df[f"{cell}_class"] == SUCCESS]
        out[cell] = {"successes": int(len(s)), "stable_usd": round(float(s[f"{cell}_usd"].sum()), 2),
                     "classes_on_step4_pairs": {k: int(v) for k, v in
                                                df[f"{cell}_class"].value_counts().items()}}
    s_set = df[f"s_class"] == SUCCESS
    for other in ("d0", "d1", "d2"):
        o = df[f"{other}_class"] == SUCCESS
        out[f"s_and_{other}"] = int((s_set & o).sum())
    out["d2_not_s"] = int(((df["d2_class"] == SUCCESS) & ~s_set).sum())
    only = df[s_set & (df["d2_class"] != SUCCESS)]
    out["s_not_d2"] = {"pairs": int(len(only)), "stable_usd": round(float(only["s_usd"].sum()), 2),
                       "max_pair_usd": round(float(only["s_usd"].max()), 2) if len(only) else 0.0,
                       "d1_class": {k: int(v) for k, v in only["d1_class"].value_counts().items()}}
    return out


# ----------------------------------------------------------------------------- one chain
def chain_block(chain: str) -> dict:
    out = lambda n: STACK_RESULTS / n  # noqa: E731
    pairs = pd.read_csv(out(f"relabel_{chain}_pairs.csv"), dtype=str)
    logs = pd.read_csv(out(f"relabel_{chain}_logs.csv"))
    logs["tx_hash"] = logs["tx_hash"].str.lower()
    logs["usd"] = rt.stable_floor(chain, logs)
    tt = pq.read_table(out(f"relabel_{chain}_txs.parquet")).to_pandas()
    tx_from = {st.hex_of(h): st.hex_of(f) for h, f in zip(tt["hash"], tt["from"])}
    am = pd.read_csv(out(f"relabel_{chain}_anymatch.csv"), dtype={"victim": str, "lookalike": str})
    c_any = am.set_index(["victim", "lookalike"])["first_any_match"]
    ref = pd.read_csv(out(f"relabel_{chain}_labels.csv"), dtype={"victim": str, "lookalike": str})
    ref = ref.set_index(["victim", "lookalike"])

    key = logs.apply(lambda r: (r["sender"], r["receiver"]) if r["kind"] != "return"
                     else (r["receiver"], r["sender"]), axis=1)
    by_pair = {k: g for k, g in logs.groupby(key)}
    rows = []
    for v, lk in pairs[["victim", "lookalike"]].itertuples(index=False):
        g = by_pair.get((v, lk))
        if g is None:
            raise ValueError(f"{chain}: no logs for step-4 pair ({v}, {lk})")
        zl = g[g["kind"] == "poison_zero"]
        zeros = []
        for h, t in zip(zl["tx_hash"], zl["ts"]):
            if h not in tx_from:
                raise KeyError(f"{chain}: transaction {h} missing")
            zeros.append((int(t), tx_from[h] == v))
        out_ts = [int(t) for t in g.loc[g["kind"] == "payout", "ts"]]
        back_ts = [int(t) for t in g.loc[g["kind"] == "return", "ts"]]
        ca = c_any.get((v, lk))
        ca = None if ca is None or pd.isna(ca) else float(ca)
        row = {"victim": v, "lookalike": lk}
        for cell, (tr, sc) in CELLS.items():
            r = label_cell(zeros, out_ts, back_ts, ca, tr, sc, v == lk)
            row[f"{cell}_class"] = r["class"]
            row[f"{cell}_poison_ts"] = r["poison_ts"]
            row[f"{cell}_usd"] = loss_of(g, r)
        rows.append(row)
    df = pd.DataFrame(rows)
    check_reference(chain, df, ref)
    return summarise(df)


def check_reference(chain: str, df: pd.DataFrame, ref: pd.DataFrame) -> None:
    """The three published cells must equal relabel_<chain>_labels.csv pair by pair."""
    r = ref.loc[list(zip(df["victim"], df["lookalike"]))].reset_index(drop=True)
    for cell in ("d0", "d1", "d2"):
        bad = (df[f"{cell}_class"].to_numpy() != r[f"{cell}_class"].to_numpy()).sum()
        if bad:
            raise ValueError(f"{chain}: {cell} classes differ from step 4 in {bad} pairs")
        s = df[f"{cell}_class"] == SUCCESS
        if not (df.loc[s, f"{cell}_poison_ts"].astype(float).to_numpy()
                == r.loc[s, f"{cell}_poison_ts"].astype(float).to_numpy()).all():
            raise ValueError(f"{chain}: {cell} poison times differ from step 4")
        if abs(df.loc[s, f"{cell}_usd"].sum() - r.loc[s, f"{cell}_usd"].astype(float).sum()) > 0.01:
            raise ValueError(f"{chain}: {cell} loss differs from step 4")


def main() -> int:
    res = {"window_days": rt.WINDOW_S // 86_400,
           "cells": {"d0": "no time-respecting match, no sender check",
                     "d1": "time-respecting match, no sender check",
                     "s": "sender check (and V != L), no time-respecting match",
                     "d2": "time-respecting match and sender check (and V != L)"},
           "scope": "step-4 pairs (every pair with a non-zero V->L payment after its first "
                    "zero-value log and no earlier non-zero transfer between V and L); complete "
                    "for successes and loss, not for attempts",
           "chains": {}}
    for c in CHAINS:
        res["chains"][c] = chain_block(c)
        print(json.dumps({c: res["chains"][c]}, indent=1), flush=True)
    pooled = {}
    for cell in CELLS:
        pooled[cell] = {"successes": sum(res["chains"][c][cell]["successes"] for c in CHAINS),
                        "stable_usd": round(sum(res["chains"][c][cell]["stable_usd"]
                                                for c in CHAINS), 2)}
    for k in ("s_and_d0", "s_and_d1", "s_and_d2", "d2_not_s"):
        pooled[k] = sum(res["chains"][c][k] for c in CHAINS)
    so = [res["chains"][c]["s_not_d2"] for c in CHAINS]
    pooled["s_not_d2"] = {"pairs": sum(x["pairs"] for x in so),
                          "stable_usd": round(sum(x["stable_usd"] for x in so), 2),
                          "max_pair_usd": max(x["max_pair_usd"] for x in so)}
    res["pooled"] = pooled
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(pooled, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
