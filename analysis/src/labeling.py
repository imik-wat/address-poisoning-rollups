"""Labelling pilot — confirm heuristic poisoning candidates by on-chain payout tracing.

The protocol's primary, non-circular positive signal (docs/LABELLING_PROTOCOL.md §4): a
candidate (victim V, lookalike L) is a CONFIRMED SUCCESSFUL attack if, after being poisoned,
V sends a real-value transfer of a legit token TO L within a window. This needs no external
label provider, so it cannot merely re-learn Etherscan tags.

Given a small candidate set (tens of pairs), we scan the data once for every legit transfer
V->L (both the zero-value poison and any non-zero payout), resolve timestamps, and classify:
  poisoning_success  — a non-zero V->L legit transfer strictly after the poison, within dt
  poisoning_attempt  — no such payout
Guard: a prior legit V<->L relationship before the poison downgrades to 'known_counterparty'
(L was not a fresh lookalike for this victim).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .dataio import ZERO_DATA, _timestamp_to_int, chunk_dirs
from .heuristic import ADDRESS_HEX_LEN

PAYOUT_WINDOW_S = 30 * 24 * 3600  # dt = 30 days (docs/LABELLING_PROTOCOL.md §12)


def _topics(addrs):
    pad = "0x" + "0" * (64 - ADDRESS_HEX_LEN)
    return [pad + a[2:] for a in addrs]


def _completed(chain_dir):
    return [cd for cd in chunk_dirs(chain_dir)
            if (cd / "logs.parquet").exists() and (cd / "_DONE").exists()]


# --- worker: all legit transfers among the attack addresses (both directions) ---
_LEGIT = _VL = None


def _init(legit, vl_topics):
    global _LEGIT, _VL
    import pyarrow as pa
    _LEGIT = pa.array(legit)
    _VL = pa.array(vl_topics)
    pa.set_cpu_count(1)


def _work(lp: str):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(lp)
    out = []
    cols = ["address", "data", "topic1", "topic2", "transaction_hash", "block_number"]
    for b in pf.iter_batches(batch_size=250_000, columns=cols):
        sub = b.filter(pc.and_(pc.and_(
            pc.is_in(b.column("address"), value_set=_LEGIT),
            pc.is_in(b.column("topic1"), value_set=_VL)),
            pc.is_in(b.column("topic2"), value_set=_VL)))
        if not sub.num_rows:
            continue
        t1 = sub.column("topic1").to_pylist()
        t2 = sub.column("topic2").to_pylist()
        data = sub.column("data").to_pylist()
        tok = sub.column("address").to_pylist()
        txh = sub.column("transaction_hash").to_pylist()
        blk = sub.column("block_number").to_pylist()
        for i in range(sub.num_rows):
            out.append(("0x" + t1[i][-ADDRESS_HEX_LEN:], "0x" + t2[i][-ADDRESS_HEX_LEN:],
                        tok[i].lower(), data[i] == ZERO_DATA, txh[i], int(blk[i])))
    return out


def trace_transfers(chain_dir, legit, addresses, workers=4) -> pd.DataFrame:
    """All legit transfers between any two of `addresses` (both directions) — captures the
    zero-value poison and any real payout, victim<->lookalike, for cluster-aware analysis."""
    logs = [str(cd / "logs.parquet") for cd in _completed(chain_dir)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(sorted(legit), _topics(addresses))) as ex:
        for part in ex.map(_work, logs):
            rows.extend(part)
    return pd.DataFrame(rows, columns=["sender", "receiver", "token", "is_zero", "tx_hash", "block"])


def resolve_timestamps(chain_dir, blocks: set[int]) -> dict[int, int]:
    """block_number -> unix ts for the given blocks (scans small blocks.parquet with a filter)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    want = pd.array(sorted(blocks)) if blocks else []
    ts: dict[int, int] = {}
    if not blocks:
        return ts
    for cd in _completed(chain_dir):
        d = ds.dataset(cd / "blocks.parquet", format="parquet")
        t = d.to_table(filter=ds.field("number").isin(list(blocks)), use_threads=True)
        if t.num_rows:
            nums = t.column("number").to_pylist()
            times = _timestamp_to_int(pd.Series(t.column("timestamp").to_pylist()))
            for n, tv in zip(nums, times):
                ts[int(n)] = int(tv)
    return ts


def attach_timestamps(transfers: pd.DataFrame, ts: dict[int, int]) -> pd.DataFrame:
    t = transfers.copy()
    t["ts"] = t["block"].map(ts)
    return t


LABEL_COLUMNS = ["victim", "lookalike", "class", "confidence_tier", "payout_observed",
                 "n_poison_transfers", "n_payouts", "delta_t_seconds"]


def _label_attacks_loop(attacks: pd.DataFrame, transfers: pd.DataFrame,
                        cluster_of: dict[str, str] | None = None,
                        window_s: int = PAYOUT_WINDOW_S) -> pd.DataFrame:
    """Reference (O(attacks x transfers)) implementation — the correctness oracle for the
    vectorised ``label_attacks``. Kept for the equivalence tests; do not use at scale
    (it iterrows over every attack, intractable beyond a few thousand)."""
    t = transfers
    cluster_members: dict[str, set[str]] = defaultdict(set)
    if cluster_of:
        for lk, cid in cluster_of.items():
            cluster_members[cid].add(lk)

    labels = []
    for _, a in attacks.drop_duplicates(["victim", "lookalike"]).iterrows():
        v, lk = a["victim"], a["lookalike"]
        attacker = cluster_members[cluster_of[lk]] if (cluster_of and lk in cluster_of) else {lk}
        poison = t[(t["sender"] == v) & (t["receiver"] == lk) & t["is_zero"]]
        if poison.empty:
            continue
        poison_ts = int(poison["ts"].min())
        real_vl = t[(((t["sender"] == v) & (t["receiver"] == lk))
                     | ((t["sender"] == lk) & (t["receiver"] == v))) & (~t["is_zero"])]
        prior = bool((real_vl["ts"] < poison_ts).any())
        payout = t[(t["sender"] == v) & (t["receiver"].isin(attacker)) & (~t["is_zero"])
                   & (t["ts"] > poison_ts) & (t["ts"] <= poison_ts + window_s)]
        if prior:
            cls, tier = "known_counterparty", "excluded"
        elif len(payout):
            cls, tier = "poisoning_success", "silver"
        else:
            cls, tier = "poisoning_attempt", "silver"
        payout_ts = int(payout["ts"].min()) if len(payout) else None
        labels.append({
            "victim": v, "lookalike": lk, "class": cls, "confidence_tier": tier,
            "payout_observed": bool(len(payout)), "n_poison_transfers": int(len(poison)),
            "n_payouts": int(len(payout)),
            "delta_t_seconds": (payout_ts - poison_ts) if payout_ts else None,
        })
    return pd.DataFrame(labels)


def label_attacks(attacks: pd.DataFrame, transfers: pd.DataFrame,
                  cluster_of: dict[str, str] | None = None,
                  window_s: int = PAYOUT_WINDOW_S) -> pd.DataFrame:
    """Classify each (victim, lookalike) attack by downstream payout tracing.

    transfers: all legit transfers among the attack addresses, with a 'ts' column.
    cluster_of: optional lookalike -> cluster id; when given, a payout to ANY lookalike in
    the same cluster counts (cluster-aware tracing), not just the exact lookalike.

    Vectorised (groupby/merge) — semantically identical to ``_label_attacks_loop`` (asserted by
    the equivalence tests) but scales to millions of attacks. Row order is not significant.
    """
    A = attacks.drop_duplicates(["victim", "lookalike"])[["victim", "lookalike"]] \
        .reset_index(drop=True)
    t = transfers
    if A.empty or t.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    is_zero = t["is_zero"].to_numpy(dtype=bool)
    zero = t.loc[is_zero, ["sender", "receiver", "ts"]]
    nz = t.loc[~is_zero, ["sender", "receiver", "ts"]]

    # --- poison: zero-value victim->lookalike; attacks with no poison are dropped ---
    if zero.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    pg = (zero.groupby(["sender", "receiver"], sort=False)["ts"]
          .agg(poison_ts="min", n_poison_transfers="size").reset_index()
          .rename(columns={"sender": "victim", "receiver": "lookalike"}))
    A = A.merge(pg, on=["victim", "lookalike"], how="inner")
    if A.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    # --- attack cluster id: cluster_of[lk] (cluster-aware) or lk itself (direct) ---
    if cluster_of:
        A["acid"] = A["lookalike"].map(cluster_of).fillna(A["lookalike"])
    else:
        A["acid"] = A["lookalike"]

    # --- prior: any non-zero transfer between {v, lk} (either direction) strictly before poison ---
    if not nz.empty:
        s, r = nz["sender"].to_numpy(), nz["receiver"].to_numpy()
        swap = s <= r
        pair = pd.DataFrame({"pa": np.where(swap, s, r), "pb": np.where(swap, r, s),
                             "ts": nz["ts"].to_numpy()})
        pair_min = pair.groupby(["pa", "pb"], sort=False)["ts"].min() \
            .reset_index(name="pair_min_ts")
        av, al = A["victim"].to_numpy(), A["lookalike"].to_numpy()
        aswap = av <= al
        A["pa"], A["pb"] = np.where(aswap, av, al), np.where(aswap, al, av)
        A = A.merge(pair_min, on=["pa", "pb"], how="left")
        A["prior"] = A["pair_min_ts"].notna() & (A["pair_min_ts"] < A["poison_ts"])
        A = A.drop(columns=["pa", "pb", "pair_min_ts"])
    else:
        A["prior"] = False

    # --- payout: non-zero victim->(receiver in same cluster as lk), in (poison_ts, +window] ---
    A["n_payouts"], A["payout_ts"] = 0, np.nan
    if not nz.empty:
        pay = nz.rename(columns={"sender": "victim"}).copy()
        # acid_of(receiver) == acid_of(lookalike) reproduces the loop's attacker set exactly:
        # a clustered lookalike -> its cluster root; anything else -> itself. A non-lookalike
        # receiver maps to itself and so never collides with a cluster root (roots are lookalikes).
        if cluster_of:
            pay["acid"] = pay["receiver"].map(cluster_of).fillna(pay["receiver"])
        else:
            pay["acid"] = pay["receiver"]
        if not pay.empty:
            j = A[["victim", "lookalike", "acid", "poison_ts"]].merge(
                pay[["victim", "acid", "ts"]], on=["victim", "acid"], how="inner")
            j = j[(j["ts"] > j["poison_ts"]) & (j["ts"] <= j["poison_ts"] + window_s)]
            if not j.empty:
                pa = (j.groupby(["victim", "lookalike"], sort=False)["ts"]
                      .agg(n_payouts="size", payout_ts="min").reset_index())
                A = A.drop(columns=["n_payouts", "payout_ts"]).merge(
                    pa, on=["victim", "lookalike"], how="left")
                A["n_payouts"] = A["n_payouts"].fillna(0).astype(int)

    # --- classify (prior takes precedence, exactly as the loop) ---
    A["payout_observed"] = A["n_payouts"] > 0
    A["class"] = np.where(A["prior"], "known_counterparty",
                 np.where(A["payout_observed"], "poisoning_success", "poisoning_attempt"))
    A["confidence_tier"] = np.where(A["prior"], "excluded", "silver")
    A["delta_t_seconds"] = np.where(A["payout_ts"].notna(),
                                    A["payout_ts"] - A["poison_ts"], np.nan)
    A["n_poison_transfers"] = A["n_poison_transfers"].astype(int)
    return A[LABEL_COLUMNS].reset_index(drop=True)
