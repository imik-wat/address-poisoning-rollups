"""Sensitivity of D2's known-counterparty exclusion to dust.

Purpose
-------
D2 excludes a pair (V, L) as a known counterparty if any non-zero registry-token transfer between V
and L, in either direction, precedes its poison. An attacker's own dust (a transfer below one
dollar) is such a transfer, so a dust lure sent before the zero-value lure can make the pair a
known counterparty and remove it from the successes. This check relabels the D2 known
counterparties with transfers below one dollar not counted as a relationship:

  prior      the non-zero transfers between V and L strictly before the D2 poison (either direction);
  valued     a prior transfer of a stablecoin or WETH worth at least one dollar, or of any other
             registry token (unpriced, so counted as a relationship: conservative);
  relabel    a pair with prior transfers but no valued one is a success if V pays L a non-zero
             registry-token amount within 30 days after the poison (the label's own rule),
             an attempt otherwise. The poison is unchanged.

Only the known-counterparty side is varied. Dust also enters the time-respecting match (an address
of L's displayed form that only sent dust to V counts as a counterparty); that side is not varied,
and varying it could only remove successes.

Coverage: the transfers come from WORK/wp3_dust/<chain>/pairlogs.parquet (every registry-token log
between V and L of the dust-lure candidates, checks/wp3_dust.py). A D2 known counterparty outside
those candidates received no dust from L after the first contact with an address of its form, and
keeps its class; their number is reported.

Inputs: WP2a pairs (wp2b_pairs.parquet, addresses.npy), the dust candidates and their logs, the
pinned price snapshot (wp2c_dossier.load_pricer). Output: results/dust_known_sensitivity.json.
Failure modes: raises if a covered pair has no prior transfer in the logs (the logs would not
reproduce its class), if a WETH day is missing from the prices, or if a stablecoin or WETH has no
decimals. Memory: the logs of the covered pairs of one chain (chains run one at a time).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402
import keymatch as km  # noqa: E402
import wp2c_dossier as D  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402

DUST_WORK = WP2A_WORK.parent / "wp3_dust"
CHAINS = ("arbitrum-one", "optimism", "base")
WINDOW_S = 30 * 86_400
DUST_USD = 1.0
KNOWN = 1                                   # wp2b_label.CLASSES.index("known_counterparty")
OUT = STACK_RESULTS / "dust_known_sensitivity.json"


# ----------------------------------------------------------------------------- pure helpers
def row_usd(token: str, data: str, ts: int, symbols: dict, decimals: dict, close) -> float | None:
    """Dollar value of one transfer of a stablecoin or WETH; None for any other registry token."""
    sym = symbols.get(token)
    if sym in D.STABLE_SYMBOLS:
        return int(data, 16) / 10 ** decimals[token]
    if sym == "WETH":
        day = dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).date().isoformat()
        return int(data, 16) / 10 ** decimals[token] * close(day)
    return None


def relabel_pair(tp: int, out_rows: list, back_rows: list, usd, stable: set) -> dict:
    """Class of one D2 known counterparty with transfers below one dollar ignored.

    tp: D2 poison time. out_rows / back_rows: (ts, token, data) of the non-zero V->L / L->V
    transfers. usd(token, data, ts) -> float or None. stable: stablecoin contracts (the floor
    counts their payments only). Returns the class (known_counterparty,
    poisoning_success, poisoning_attempt) and, for a success, its payments in the window."""
    prior = [r for r in out_rows + back_rows if r[0] < tp]
    if not prior:
        raise ValueError("a known counterparty without a prior non-zero transfer in the logs")
    valued = [r for r in prior if (u := usd(r[1], r[2], r[0])) is None or u >= DUST_USD]
    if valued:
        return {"class": "known_counterparty"}
    pay = [r for r in out_rows if tp < r[0] <= tp + WINDOW_S]
    if not pay:
        return {"class": "poisoning_attempt"}
    vals = [usd(r[1], r[2], r[0]) for r in pay]
    return {"class": "poisoning_success", "payments": len(pay),
            "max_payment_usd": max((v for v in vals if v is not None), default=None),
            "any_payment_unpriced": any(v is None for v in vals),
            "stable_usd": sum(usd(r[1], r[2], r[0]) or 0.0 for r in pay if r[1] in stable)}


def summarise(recs: list[dict], d2_known: int, covered: int) -> dict:
    cls = pd.Series([r["class"] for r in recs], dtype=object)
    s = [r for r in recs if r["class"] == "poisoning_success"]
    return {"d2_known_counterparties": d2_known, "covered_by_dust_logs": covered,
            "not_covered_keep_class": d2_known - covered,
            "relabelled": {k: int(v) for k, v in cls.value_counts().items()},
            "new_successes": len(s),
            "new_successes_with_payment_of_1_usd_or_more_or_unpriced": sum(
                1 for r in s if r["any_payment_unpriced"] or (r["max_payment_usd"] or 0) >= DUST_USD),
            "new_successes_stable_usd": round(sum(r["stable_usd"] for r in s), 2)}


# ----------------------------------------------------------------------------- one chain
def chain_block(chain: str) -> dict:
    wd = WP2A_WORK / chain
    dictionary = np.load(wd / "addresses.npy", mmap_mode="r")
    wp = pq.read_table(wd / "wp2b_pairs.parquet", columns=["v", "l", "d2_code", "d2_poison_ts"])
    wp = wp.filter(pc.equal(wp.column("d2_code"), KNOWN)).to_pandas()
    d2_known = len(wp)
    vs = np.asarray(dictionary[wp["v"].to_numpy()]).astype("U40")
    ls = np.asarray(dictionary[wp["l"].to_numpy()]).astype("U40")
    tp = dict(zip(zip(("0x" + vs).tolist(), ("0x" + ls).tolist()), wp["d2_poison_ts"].tolist()))
    del wp, vs, ls

    cand = pq.read_table(DUST_WORK / chain / "lure_candidates.parquet", columns=["v", "l"])
    cset = {("0x" + bytes(a).decode(), "0x" + bytes(b).decode())
            for a, b in zip(cand.column("v").to_pylist(), cand.column("l").to_pylist())}
    targets = {k: t for k, t in tp.items() if k in cset}
    del cand, cset
    keys = pa.array(sorted({a + b for a, b in targets} | {b + a for a, b in targets}))

    parts = []
    pf = pq.ParquetFile(DUST_WORK / chain / "pairlogs.parquet")
    for b in pf.iter_batches(columns=["sender", "receiver", "token", "data", "ts"],
                             batch_size=4_000_000):
        k = pc.binary_join_element_wise(b.column("sender"), b.column("receiver"), "")
        m = pc.and_(pc.is_in(k, value_set=keys),
                    pc.not_equal(pc.utf8_lower(b.column("data")), km.ZERO_DATA))
        sub = b.filter(m)
        if sub.num_rows:
            parts.append(sub.to_pandas())
        print(f"  {chain}: {sum(len(p) for p in parts):,} rows kept", file=sys.stderr, flush=True)
    logs = pd.concat(parts, ignore_index=True)
    logs["token"] = logs["token"].str.lower()
    logs["data"] = logs["data"].str.lower()

    pr = D.load_pricer(chain)
    stable = {t for t, s in pr.symbols.items() if s in D.STABLE_SYMBOLS}
    for t, s in pr.symbols.items():
        if (s in D.STABLE_SYMBOLS or s == "WETH") and t not in pr.decimals:
            raise ValueError(f"{chain}: no decimals for {s} {t}")
    usd = lambda tok, d, ts: row_usd(tok, d, ts, pr.symbols, pr.decimals, pr.close)  # noqa: E731

    rows = {}
    for s_, r_, tok, d, t in logs[["sender", "receiver", "token", "data", "ts"]].itertuples(index=False):
        rows.setdefault((s_, r_), []).append((int(t), tok, d))
    recs = []
    for (v, l_), t in targets.items():
        rec = relabel_pair(int(t), rows.get((v, l_), []), rows.get((l_, v), []), usd, stable)
        recs.append(rec)
    return summarise(recs, d2_known, len(targets))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chains", nargs="*", default=list(CHAINS))
    a = ap.parse_args(argv)
    res = json.loads(OUT.read_text()) if OUT.exists() else {"chains": {}}
    res.update({"dust_usd": DUST_USD, "window_days": WINDOW_S // 86_400,
                "rule": "prior transfers below one dollar (stablecoins, WETH) not counted as a "
                        "relationship; other registry tokens always counted; poison unchanged; "
                        "the time-respecting match is not varied"})
    for c in a.chains:
        res["chains"][c] = chain_block(c)
        print(json.dumps({c: res["chains"][c]}, indent=1), flush=True)
    done = [c for c in CHAINS if c in res["chains"]]
    keys = ["d2_known_counterparties", "covered_by_dust_logs", "not_covered_keep_class",
            "new_successes", "new_successes_with_payment_of_1_usd_or_more_or_unpriced"]
    res["pooled"] = {k: sum(res["chains"][c][k] for c in done) for k in keys}
    res["pooled"]["new_successes_stable_usd"] = round(
        sum(res["chains"][c]["new_successes_stable_usd"] for c in done), 2)
    res["pooled"]["chains"] = done
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
