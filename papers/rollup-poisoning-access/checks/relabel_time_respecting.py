"""Time-respecting relabelling of zero-type poisoning successes (plan 2b, step 4).

Purpose
-------
Label D0, the detection pipeline's label (analysis/src/labeling.py), calls a pair (victim V, lookalike L) a success if V
pays L a non-zero registry-token amount within 30 days after the poison, the earliest zero-value
V->L transfer, and excludes the pair if V and L exchanged a non-zero amount before it. The pair
itself comes from matching L against V's counterparties over V's FULL history, so the match can
rest on a counterparty C that V met only after the poison (plan 2b). This script relabels every
pair under three definitions, each with the label's own window and exclusion rule:

  D0  the pipeline's definition: poison = earliest zero-value V->L transfer. Must reproduce the
      pipeline's success set exactly; the script raises if it does not (validation of the reimplementation).
  D1  time-respecting matching: poison = earliest zero-value V->L transfer at a time t such that
      V had a legitimate transfer (detect.py's history rule) strictly before t with SOME address
      X != L sharing L's first and last four hex characters (keymatch.py), the detector's own
      rule restricted to the past. A pair with no such transfer is `no_time_respecting_poison`.
      D1b / D2b (reported for comparison, the first version of 28 Nov) test only the detector's
      recorded best match C, which undercounts time-respecting pairs when L matches several
      counterparties.
  D2  D1, and the poison transaction was not signed by V (an attacker cannot sign from V's
      address; plan 2b step 3), and V != L. Poison = earliest zero-value V->L transfer that meets
      the D1 condition and whose transaction sender is not V.

The window (30 days) and the strict inequalities are those of labeling.label_attacks.

Stages (each writes its output to results/ of this tree and can be re-run alone)
  prefilter  results/<chain>_attack_transfers.csv + _labelled_direct.csv -> relabel_<chain>_pairs.csv
             Keeps pairs label D0 did not exclude that have a non-zero V->L transfer after
             the first zero-value one. Exact: every definition puts its poison at or after the
             first zero-value transfer, so a pair outside this set cannot be a success under any.
  contacts   matched C (from _ztt_candidates.csv) and the first V<->C contact (corpus scan)
             -> relabel_<chain>_contacts.csv
  logs       every registry-token Transfer log between V and L of each kept pair, with hash,
             value and time (corpus scan) -> relabel_<chain>_logs.csv; cross-checked against
             attack_transfers (same rows by (sender, receiver, is_zero, ts) multiset) or raises.
  tx         the transactions of the zero-value logs and payouts -> relabel_<chain>_txs.parquet
  label      the three definitions -> relabel_<chain>_labels.csv, relabel_<chain>.json

Failure modes: raises on a missing input, a missing transaction, a log set that disagrees with
attack_transfers, or a D0 success set that differs from the pipeline's. Never drops a pair silently.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, ROOT_RESULTS, STACK_RESULTS, WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WINDOW_S = 30 * 24 * 3600  # labeling.PAYOUT_WINDOW_S
NEG_INF = -math.inf


# ----------------------------------------------------------------------------- pure logic
def base_chain(name: str) -> str:
    """'arbitrum-one@cap1024' -> 'arbitrum-one'. A variant names the result files of a
    sensitivity run (results/<name>_*.csv); the corpus, registry and transactions are those of
    its base chain."""
    return name.split("@", 1)[0]


def label_pair(zeros: list[tuple[int, bool]], out_ts: list[int], back_ts: list[int],
               c_first: float | None, need_other_signer: bool,
               window_s: int = WINDOW_S) -> dict:
    """Label one pair.

    zeros: (ts, signed_by_victim) of every zero-value V->L log. out_ts / back_ts: times of the
    non-zero V->L / L->V transfers. c_first: earliest first contact of V with any matched C
    (NEG_INF for D0, None if V never had a contact). need_other_signer: the D2 condition.
    Returns class, poison_ts, payout_ts, n_payouts.
    """
    if c_first is None:
        return {"class": "no_time_respecting_poison", "poison_ts": None, "payout_ts": None,
                "n_payouts": 0}
    eligible = [t for t, by_v in zeros if c_first < t and not (need_other_signer and by_v)]
    if not eligible:
        cls = "no_other_signed_poison" if need_other_signer and any(
            c_first < t for t, _ in zeros) else "no_time_respecting_poison"
        if not zeros:
            raise ValueError("pair without a zero-value transfer")
        return {"class": cls, "poison_ts": None, "payout_ts": None, "n_payouts": 0}
    tp = min(eligible)
    if any(t < tp for t in out_ts) or any(t < tp for t in back_ts):
        return {"class": "known_counterparty", "poison_ts": tp, "payout_ts": None, "n_payouts": 0}
    pays = sorted(t for t in out_ts if tp < t <= tp + window_s)
    if pays:
        return {"class": "poisoning_success", "poison_ts": tp, "payout_ts": pays[0],
                "n_payouts": len(pays)}
    return {"class": "poisoning_attempt", "poison_ts": tp, "payout_ts": None, "n_payouts": 0}


def candidate_pairs(agg: pd.DataFrame) -> set[tuple[str, str]]:
    """Directed pairs with a non-zero transfer after their first zero-value transfer.

    agg: columns sender, receiver, is_zero, ts_min, ts_max (one row per directed pair and kind).
    """
    z = agg[agg["is_zero"]].set_index(["sender", "receiver"])["ts_min"]
    nz = agg[~agg["is_zero"]].set_index(["sender", "receiver"])["ts_max"]
    j = pd.concat([z.rename("z"), nz.rename("nz")], axis=1, join="inner")
    return set(j.index[j["nz"] > j["z"]])


# ----------------------------------------------------------------------------- stages
def _out(name: str) -> Path:
    STACK_RESULTS.mkdir(parents=True, exist_ok=True)
    return STACK_RESULTS / name


def stage_prefilter(chain: str) -> dict:
    src = ROOT_RESULTS / f"{chain}_attack_transfers.csv"
    opts = pacsv.ConvertOptions(column_types={"sender": pa.string(), "receiver": pa.string(),
                                              "token": pa.string(), "is_zero": pa.bool_(),
                                              "ts": pa.int64()},
                                include_columns=["sender", "receiver", "is_zero", "ts"])
    parts, rows = [], 0
    reader = pacsv.open_csv(src, read_options=pacsv.ReadOptions(block_size=256 << 20),
                            convert_options=opts)
    for batch in reader:
        rows += batch.num_rows
        t = pa.Table.from_batches([batch])
        parts.append(t.group_by(["sender", "receiver", "is_zero"])
                     .aggregate([("ts", "min"), ("ts", "max")]))
        print(f"  {chain}: {rows:,} rows", file=sys.stderr, flush=True)
    agg = pa.concat_tables(parts).group_by(["sender", "receiver", "is_zero"]).aggregate(
        [("ts_min", "min"), ("ts_max", "max")]).to_pandas()
    agg = agg.rename(columns={"ts_min_min": "ts_min", "ts_max_max": "ts_max"})
    cand = candidate_pairs(agg)
    keep = []
    for part in pd.read_csv(ROOT_RESULTS / f"{chain}_labelled_direct.csv",
                            usecols=["victim", "lookalike", "class"], dtype=str,
                            chunksize=2_000_000):
        m = [(v, lk) in cand for v, lk in zip(part["victim"], part["lookalike"])]
        keep.append(part[m])
    kept = pd.concat(keep, ignore_index=True).rename(columns={"class": "pipeline_class"})
    kept = kept[kept["pipeline_class"] != "known_counterparty"].reset_index(drop=True)
    kept.to_csv(_out(f"relabel_{chain}_pairs.csv"), index=False)
    s = {"chain": chain, "attack_transfer_rows": rows, "directed_pairs": int(
        agg[["sender", "receiver"]].drop_duplicates().shape[0]),
        "pairs_kept": int(len(kept)),
        "kept_by_pipeline_class": {k: int(v) for k, v in kept["pipeline_class"].value_counts().items()}}
    _out(f"relabel_{chain}_prefilter.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def stage_contacts(chain: str, workers: int) -> dict:
    import lookahead_matching as lm
    pairs_df = pd.read_csv(_out(f"relabel_{chain}_pairs.csv"), dtype=str)
    pairs = set(zip(pairs_df["victim"], pairs_df["lookalike"]))
    matched = lm.matched_counterparties(chain, pairs)
    missing = pairs - set(matched)
    if missing:
        raise ValueError(f"{len(missing)} kept pairs have no matched counterparty, e.g. "
                         f"{sorted(missing)[:3]}")
    victims = {v for v, _ in pairs}
    targets = {lm.unordered(v, c) for (v, _), cs in matched.items() for c in cs}
    legit = {"0x" + a for a in lm.registry.load_token_registry(base_chain(chain)).legit_addresses}
    first = lm.scan_first_contact(base_chain(chain), victims, legit, targets, workers)
    rows = [(v, lk, c, first.get(lm.unordered(v, c))) for (v, lk), cs in matched.items()
            for c in sorted(cs)]
    df = pd.DataFrame(rows, columns=["victim", "lookalike", "counterparty", "first_contact"])
    df.to_csv(_out(f"relabel_{chain}_contacts.csv"), index=False)
    return {"chain": chain, "pairs": len(pairs), "pair_counterparty_rows": len(df),
            "without_contact": int(df["first_contact"].isna().sum())}


def stage_matches(chain: str, workers: int) -> dict:
    """Earliest contact of V with ANY address X != L of L's 4/4 display key (keymatch)."""
    import keymatch as km
    import numpy as np
    pairs_df = pd.read_csv(_out(f"relabel_{chain}_pairs.csv"), dtype=str)
    V = np.array([x[2:].lower().encode() for x in pairs_df["victim"]], dtype="S40")
    L = np.array([x[2:].lower().encode() for x in pairs_df["lookalike"]], dtype="S40")
    vu = np.unique(V)
    tk = km.target(np.searchsorted(vu, V), km.key32(L))
    legit = ["0x" + a for a in registry_of(chain).legit_addresses]
    work = WORK / "relabel" / chain
    tab = km.scan(base_chain(chain), vu, np.unique(tk), legit, work, workers, "relabel")
    t = tab.set_index("tk")
    rows = []
    for k, lk_ in zip(tk.tolist(), L):
        if k in t.index:
            r = t.loc[k]
            x2 = r["x2"] if isinstance(r["x2"], (bytes, bytearray)) else b""
            c = km.first_other_than(np.array([lk_], dtype="S40"), np.array([r["x1"]], dtype="S40"),
                                    np.array([r["t1"]]), np.array([x2], dtype="S40"),
                                    np.array([r["t2"]]))[0]
        else:
            c = km.INF
        rows.append(None if c == km.INF else int(c))
    out = pairs_df[["victim", "lookalike"]].assign(first_any_match=rows)
    out.to_csv(_out(f"relabel_{chain}_anymatch.csv"), index=False)
    return {"chain": chain, "pairs": int(len(out)),
            "without_any_match": int(out["first_any_match"].isna().sum())}


def registry_of(chain: str):
    import success_transactions as st
    return st.registry.load_token_registry(base_chain(chain))


def stage_logs(chain: str, workers: int) -> dict:
    import success_transactions as st
    from concurrent.futures import ProcessPoolExecutor
    pairs_df = pd.read_csv(_out(f"relabel_{chain}_pairs.csv"), dtype=str)
    pairs = set(zip(pairs_df["victim"], pairs_df["lookalike"]))
    padded = {st.pad(a) for p in pairs for a in p}
    legit = {"0x" + a for a in st.registry.load_token_registry(base_chain(chain)).legit_addresses}
    chunks = [c for c in sorted(corpus_glob(st.CORPUS, base_chain(chain)))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(st._scan_chunk, [(str(c), padded, legit, pairs)
                                                         for c in chunks]), 1):
            rows.extend(part)
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows, columns=["sender", "receiver", "token", "data", "tx_hash",
                                     "log_index", "block_number", "ts", "kind"])
    df = df.sort_values(["block_number", "log_index"]).reset_index(drop=True)
    df.to_csv(_out(f"relabel_{chain}_logs.csv"), index=False)
    return {"chain": chain, **crosscheck_logs(chain, df, pairs)}


def crosscheck_logs(chain: str, df: pd.DataFrame, pairs: set[tuple[str, str]]) -> dict:
    """The corpus scan and attack_transfers must hold the same V<->L rows, or raise."""
    scan = Counter((s, r, d == "0x" + "0" * 64, int(t))
                   for s, r, d, t in zip(df["sender"], df["receiver"], df["data"], df["ts"]))
    both = pairs | {(lk, v) for v, lk in pairs}
    ref: Counter = Counter()
    for part in pd.read_csv(ROOT_RESULTS / f"{chain}_attack_transfers.csv",
                            usecols=["sender", "receiver", "is_zero", "ts"],
                            chunksize=5_000_000, dtype={"sender": str, "receiver": str}):
        m = [(s, r) in both for s, r in zip(part["sender"], part["receiver"])]
        sub = part[m]
        # the scan keeps reverse-direction (L->V) rows only when non-zero; so does the label
        for s, r, z, t in zip(sub["sender"], sub["receiver"], sub["is_zero"], sub["ts"]):
            if (s, r) in pairs or not bool(z):
                ref[(s, r, bool(z), int(t))] += 1
    if scan != ref:
        only_scan, only_ref = scan - ref, ref - scan
        raise ValueError(f"{chain}: log scan and attack_transfers disagree: "
                         f"{sum(only_scan.values())} rows only in the scan, "
                         f"{sum(only_ref.values())} only in attack_transfers, e.g. "
                         f"{list(only_scan)[:2]} / {list(only_ref)[:2]}")
    return {"logs": int(len(df)), "crosscheck": "identical to attack_transfers"}


def stage_tx(chain: str) -> dict:
    import success_transactions as st
    st.load_env_token()
    from src import fetch_hypersync_tx as ftx
    from hypersync import TransactionField as F
    logs = pd.read_csv(_out(f"relabel_{chain}_logs.csv"))
    logs = logs[logs["kind"].isin(["poison_zero", "payout"])]
    hashes = sorted(set(logs["tx_hash"].str.lower()))
    fields = [F.HASH, F.BLOCK_NUMBER, F.FROM, F.TO, F.SIGHASH, F.STATUS]
    res = ftx.query_transactions_verified(base_chain(chain), ftx.hash_selections(hashes),
                                          require_fields=["from", "to"],
                                          from_block=int(logs["block_number"].min()),
                                          to_block=int(logs["block_number"].max()) + 1,
                                          fields=fields)
    pq.write_table(res["table"], _out(f"relabel_{chain}_txs.parquet"))
    s = st.tx_summary(chain, hashes, res["table"], res.get("field_coverage"), res.get("rounds"))
    if s["missing"]:
        raise ValueError(f"{chain}: {s['missing']} transactions missing: {s}")
    return s


def stable_floor(chain: str, logs: pd.DataFrame) -> pd.Series:
    """USD at the $1 peg of each payout log in a registry stablecoin (else 0)."""
    from victim_families import STABLE_SYMBOLS
    chain = base_chain(chain)
    reg = json.loads((ANALYSIS / "config" / "tokens.json").read_text())["chains"][chain]
    dec = json.loads((ANALYSIS / "config" / "token_decimals.json").read_text())[chain]
    sym = {k.lower(): str(v.get("symbol", "")).upper() for k, v in reg.items()}

    def usd(tok: str, data: str) -> float:
        if sym.get(tok.lower()) not in STABLE_SYMBOLS:
            return 0.0
        d = dec.get(tok) if tok in dec else dec.get(tok.lower())
        d = d.get("decimals") if isinstance(d, dict) else d
        if d is None:
            raise ValueError(f"no decimals for stablecoin {tok} on {chain}")
        return int(data, 16) / 10 ** int(d)
    return pd.Series([usd(t, d) for t, d in zip(logs["token"], logs["data"])], index=logs.index)


def stage_label(chain: str) -> dict:
    import success_transactions as st
    pairs_df = pd.read_csv(_out(f"relabel_{chain}_pairs.csv"), dtype=str)
    contacts = pd.read_csv(_out(f"relabel_{chain}_contacts.csv"))
    logs = pd.read_csv(_out(f"relabel_{chain}_logs.csv"))
    logs["tx_hash"] = logs["tx_hash"].str.lower()
    tt = pq.read_table(_out(f"relabel_{chain}_txs.parquet")).to_pandas()
    tx_from = {st.hex_of(h): st.hex_of(f) for h, f in zip(tt["hash"], tt["from"])}
    logs["usd"] = stable_floor(chain, logs)
    c_first = contacts.groupby(["victim", "lookalike"])["first_contact"].min()
    am = pd.read_csv(_out(f"relabel_{chain}_anymatch.csv"), dtype={"victim": str, "lookalike": str})
    c_any = am.set_index(["victim", "lookalike"])["first_any_match"]

    by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    for kind_key, g in logs.groupby(logs.apply(
            lambda r: (r["sender"], r["receiver"]) if r["kind"] != "return"
            else (r["receiver"], r["sender"]), axis=1)):
        by_pair[kind_key] = g
    rows = []
    for v, lk, pipe in pairs_df[["victim", "lookalike", "pipeline_class"]].itertuples(index=False):
        g = by_pair.get((v, lk))
        if g is None:
            raise ValueError(f"no logs for kept pair ({v}, {lk})")
        zl = g[g["kind"] == "poison_zero"]
        zeros = []
        for h, t in zip(zl["tx_hash"], zl["ts"]):
            if h not in tx_from:
                raise KeyError(f"transaction {h} missing")
            zeros.append((int(t), tx_from[h] == v))
        out_ts = [int(t) for t in g.loc[g["kind"] == "payout", "ts"]]
        back_ts = [int(t) for t in g.loc[g["kind"] == "return", "ts"]]
        cf = c_first.get((v, lk))
        cf = None if cf is None or pd.isna(cf) else float(cf)
        ca = c_any.get((v, lk))
        ca = None if ca is None or pd.isna(ca) else float(ca)
        row = {"victim": v, "lookalike": lk, "pipeline_class": pipe}
        for name, c, other in (("d0", NEG_INF, False), ("d1", ca, False), ("d2", ca, True),
                               ("d1b", cf, False), ("d2b", cf, True)):
            r = label_pair(zeros, out_ts, back_ts, c, other)
            if name in ("d2", "d2b") and v == lk and r["class"] == "poisoning_success":
                r = {**r, "class": "self_pair"}
            usd = 0.0
            if r["class"] == "poisoning_success":
                p = g[(g["kind"] == "payout") & (g["ts"] > r["poison_ts"])
                      & (g["ts"] <= r["poison_ts"] + WINDOW_S)]
                usd = float(p["usd"].sum())
            row.update({f"{name}_class": r["class"], f"{name}_poison_ts": r["poison_ts"],
                        f"{name}_payout_ts": r["payout_ts"], f"{name}_usd": round(usd, 6)})
        rows.append(row)
    res = pd.DataFrame(rows)
    pipe = pd.read_csv(ROOT_RESULTS / f"{chain}_success_pairs_direct.csv", dtype=str)
    pipe_set = set(zip(pipe["victim"], pipe["lookalike"]))
    d0_set = set(zip(*[res.loc[res["d0_class"] == "poisoning_success", c]
                       for c in ("victim", "lookalike")]))
    if d0_set != pipe_set:
        raise ValueError(f"{chain}: D0 does not reproduce the pipeline's success set: "
                         f"{len(d0_set - pipe_set)} extra, {len(pipe_set - d0_set)} missing")
    res.to_csv(_out(f"relabel_{chain}_labels.csv"), index=False)
    s = {"chain": chain, "pairs_relabelled": int(len(res)),
         "d0_reproduces_pipeline": True, "window_days": WINDOW_S // 86400,
         "match_rule": {"d1, d2": "any counterparty X != L with L's 4/4 display key, before t",
                        "d1b, d2b": "the detector's recorded best match only, before t"}}
    for name in ("d0", "d1", "d2", "d1b", "d2b"):
        succ = res[res[f"{name}_class"] == "poisoning_success"]
        s[name] = {"classes": {k: int(v) for k, v in res[f"{name}_class"].value_counts().items()},
                   "successes": int(len(succ)), "victims": int(succ["victim"].nunique()),
                   "stable_usd": round(float(succ[f"{name}_usd"].sum()), 2)}
    s["d2_successes_that_were_d0_successes"] = int(
        ((res["d2_class"] == "poisoning_success") & (res["d0_class"] == "poisoning_success")).sum())
    _out(f"relabel_{chain}.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["prefilter", "contacts", "matches", "logs", "tx", "label",
                                      "all"])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stages = (["prefilter", "contacts", "matches", "logs", "tx", "label"] if a.stage == "all"
              else [a.stage])
    for c in a.chains:
        for stg in stages:
            fn = {"prefilter": lambda: stage_prefilter(c),
                  "contacts": lambda: stage_contacts(c, a.workers),
                  "matches": lambda: stage_matches(c, a.workers),
                  "logs": lambda: stage_logs(c, a.workers),
                  "tx": lambda: stage_tx(c), "label": lambda: stage_label(c)}[stg]
            print(json.dumps(fn()), flush=True)


if __name__ == "__main__":
    main()
