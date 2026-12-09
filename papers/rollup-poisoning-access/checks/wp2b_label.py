"""Label every attack pair of the detection pipeline's candidate set under D0, D1 and D2 (plan WP2b), and bound
what the utility cap hides.

Purpose
-------
Step 4 (checks/relabel_time_respecting.py) relabelled only the pairs that could be successes: the
D0 successes and the D0 attempts with a later payment. To report attempts, successes and
known counterparties on one definition, this script labels all attack pairs of WP2a
(checks/wp2a_candidates.py) with the same rule (labeling.label_attacks, 30-day window):

  poison     the first qualifying zero-value V->L candidate row of the pair:
               D0  any row (the detection pipeline's label),
               D1  a row whose 4/4 match is time-respecting (some X != L of L's display key had a
                   legitimate transfer with V strictly before the row),
               D2  D1, and the row's transaction is not signed by V, and V != L;
  class      known_counterparty if a non-zero V->L or L->V transfer precedes the poison,
             poisoning_success if a non-zero V->L transfer follows it within 30 days,
             poisoning_attempt otherwise; a pair without a qualifying row is not an attack
             under that definition (no_time_respecting_row, or only_victim_signed_or_self).

Stages
------
  label <chain>  WORK/<chain>/pairs.parquet + addresses.npy (WP2a) and the non-zero rows of
                 results/<chain>_attack_transfers.csv (main checkout) -> results/wp2b_<chain>.json
                 and WORK/<chain>/wp2b_pairs.parquet. Two checks raise on any difference:
                 D0 must give the pipeline class of every pair (results/<chain>_labelled_direct.csv),
                 and the D2 successes must be exactly the D2 successes of step 4
                 (results/relabel_<chain>_labels.csv), with the same poison and payout times.
  capbound       results/<chain>_detection.json -> results/wp2b_capbound.json: zero-value rows
                 of victims removed by the utility cap = ztt_candidates - sum of the best-match
                 level histogram (analysis/src/detect.py, _label: every row of a victim within
                 the cap enters the histogram, every row of a victim above it is dropped).

Failure modes: raises on a missing input, an address of attack_transfers that is not in the
WP2a dictionary, a pair of labelled_direct that is not in WP2a (or the reverse), and on either
cross-check failing. Never drops a pair silently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
from wp2a_candidates import WORK, hex40, ids_of  # noqa: E402

WINDOW_S = 30 * 24 * 3600  # labeling.PAYOUT_WINDOW_S
INF = np.iinfo(np.int64).max
CLASSES = ("no_qualifying_row", "known_counterparty", "poisoning_success", "poisoning_attempt")
CHAINS = ("optimism", "arbitrum-one", "base")
CAP_CHAINS = ("arbitrum-one", "optimism", "base", "zksync-era", "polygon-zkevm")
CAP_SENSITIVITY = {"arbitrum-one@cap1024": 1024}  # detection reruns with a larger cap


# ----------------------------------------------------------------------------- pure logic
def directed_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact uint64 key of the directed pair (a, b), ids < 2**32."""
    return (a.astype(np.uint64) << np.uint64(32)) | b.astype(np.uint64)


def label_pairs(keys: np.ndarray, tp: np.ndarray, nz_from: np.ndarray, nz_to: np.ndarray,
                nz_ts: np.ndarray, window_s: int = WINDOW_S) -> dict[str, np.ndarray]:
    """Classes of many pairs at once; the vectorised form of relabel_time_respecting.label_pair.

    keys: sorted unique directed keys (V << 32 | L). tp: poison time per key, INF if the pair has
    no qualifying row. nz_*: every non-zero transfer as (from id, to id, ts); a row counts as
    V->L for key (from, to) and as L->V for key (to, from).
    Returns code (index into CLASSES), payout_ts (INF if none) and n_payouts per key.
    """
    n = len(keys)
    finite = tp != INF
    known = np.zeros(n, dtype=bool)
    n_pay = np.zeros(n, dtype=np.int64)
    first_pay = np.full(n, INF, dtype=np.int64)
    if n and len(nz_ts):
        for k, outgoing in ((directed_key(nz_from, nz_to), True),
                            (directed_key(nz_to, nz_from), False)):
            pos = np.minimum(np.searchsorted(keys, k), n - 1)
            hit = (keys[pos] == k) & finite[pos]
            p, t = pos[hit], nz_ts[hit]
            np.logical_or.at(known, p[t < tp[p]], True)
            if outgoing:
                pay = (t > tp[p]) & (t <= tp[p] + window_s)
                np.add.at(n_pay, p[pay], 1)
                np.minimum.at(first_pay, p[pay], t[pay])
    code = np.full(n, CLASSES.index("poisoning_attempt"), dtype=np.int8)
    code[n_pay > 0] = CLASSES.index("poisoning_success")
    code[known] = CLASSES.index("known_counterparty")
    code[~finite] = CLASSES.index("no_qualifying_row")
    first_pay[code != CLASSES.index("poisoning_success")] = INF
    n_pay[code != CLASSES.index("poisoning_success")] = 0
    return {"code": code, "payout_ts": first_pay, "n_payouts": n_pay}


def class_counts(code: np.ndarray) -> dict[str, int]:
    return {c: int((code == i).sum()) for i, c in enumerate(CLASSES)}


def cap_bound(det: dict) -> dict:
    """Zero-value rows of victims above the utility cap, from one detection record."""
    hist = sum(int(x) for x in det["best_match_level_histogram"].values())
    ztt = int(det["ztt_candidates"])
    if hist > ztt:
        raise ValueError(f"{det['chain']}: histogram {hist} exceeds ztt_candidates {ztt}")
    return {"ztt_candidates": ztt, "rows_matched_within_cap": hist,
            "rows_of_capped_victims": ztt - hist,
            "share_of_rows_capped": round((ztt - hist) / ztt, 6) if ztt else None}


# ----------------------------------------------------------------------------- I/O
def _nonzero_rows(chain: str, dictionary: np.ndarray) -> tuple[np.ndarray, ...]:
    src = ROOT_RESULTS / f"{chain}_attack_transfers.csv"
    opts = pacsv.ConvertOptions(column_types={"sender": pa.string(), "receiver": pa.string(),
                                              "is_zero": pa.bool_(), "ts": pa.int64()},
                                include_columns=["sender", "receiver", "is_zero", "ts"])
    reader = pacsv.open_csv(src, read_options=pacsv.ReadOptions(block_size=256 << 20),
                            convert_options=opts)
    F, T, TS, total = [], [], [], 0
    for b in reader:
        total += b.num_rows
        b = b.filter(pc.invert(b.column("is_zero")))
        if not b.num_rows:
            continue
        f, okf = ids_of(hex40(b.column("sender")), dictionary)
        t, okt = ids_of(hex40(b.column("receiver")), dictionary)
        if not (okf & okt).all():
            raise ValueError(f"{chain}: {int((~(okf & okt)).sum())} attack_transfers rows with "
                             "an address outside the WP2a dictionary")
        F.append(f); T.append(t); TS.append(b.column("ts").to_numpy())
        print(f"  {chain}: {total:,} attack_transfers rows read", file=sys.stderr, flush=True)
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dtype=dt))
    return cat(F, np.int64), cat(T, np.int64), cat(TS, np.int64), total


def _pipeline_classes(chain: str, dictionary: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Pipeline class code per key, from labelled_direct; raises unless both sets of pairs agree."""
    code = np.full(len(keys), -1, dtype=np.int8)
    seen = 0
    for part in pd.read_csv(ROOT_RESULTS / f"{chain}_labelled_direct.csv",
                            usecols=["victim", "lookalike", "class"], dtype=str,
                            chunksize=2_000_000):
        v, okv = ids_of(hex40(part["victim"].tolist()), dictionary)
        lk, okl = ids_of(hex40(part["lookalike"].tolist()), dictionary)
        k = directed_key(v, lk)
        pos = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
        ok = okv & okl & (keys[pos] == k)
        if not ok.all():
            raise ValueError(f"{chain}: {int((~ok).sum())} labelled_direct pairs not in WP2a")
        cls = part["class"].map({c: i for i, c in enumerate(CLASSES)})
        if cls.isna().any():
            raise ValueError(f"{chain}: unknown pipeline class {set(part['class'][cls.isna()])}")
        code[pos] = cls.to_numpy().astype(np.int8)
        seen += len(part)
    if (code < 0).any() or seen != len(keys):
        raise ValueError(f"{chain}: {int((code < 0).sum())} WP2a pairs without a pipeline class "
                         f"({seen} labelled rows, {len(keys)} pairs)")
    return code


def _crosscheck_step4(chain: str, dictionary: np.ndarray, keys: np.ndarray,
                      d2: dict[str, np.ndarray], tp2: np.ndarray) -> dict:
    lab = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    s = lab[lab["d2_class"] == "poisoning_success"]
    v, okv = ids_of(hex40(s["victim"].tolist()), dictionary)
    lk, okl = ids_of(hex40(s["lookalike"].tolist()), dictionary)
    k = directed_key(v, lk)
    pos = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    if not (okv & okl & (keys[pos] == k)).all():
        raise ValueError(f"{chain}: a step-4 D2 success is not a WP2a pair")
    mine = np.flatnonzero(d2["code"] == CLASSES.index("poisoning_success"))
    if set(mine.tolist()) != set(pos.tolist()):
        a, b = set(mine.tolist()), set(pos.tolist())
        raise ValueError(f"{chain}: D2 successes differ from step 4: {len(a - b)} only here, "
                         f"{len(b - a)} only in step 4")
    p_ts = s["d2_poison_ts"].astype(float).astype(np.int64).to_numpy()
    y_ts = s["d2_payout_ts"].astype(float).astype(np.int64).to_numpy()
    if not ((tp2[pos] == p_ts).all() and (d2["payout_ts"][pos] == y_ts).all()):
        raise ValueError(f"{chain}: D2 successes agree as a set but not in poison/payout times")
    usd = float(s["d2_usd"].astype(float).sum())
    return {"status": "identical (set, poison and payout times)", "successes": int(len(s)),
            "stable_usd_from_step4": round(usd, 2)}


# ----------------------------------------------------------------------------- stages
def stage_label(chain: str) -> dict:
    out = WORK / chain
    dictionary = np.load(out / "addresses.npy")
    pairs = pq.read_table(out / "pairs.parquet").to_pandas()
    if "first_tr_ts" not in pairs:
        raise ValueError(f"{chain}: pairs.parquet predates first_tr_ts; rerun WP2a classify")
    keys = directed_key(pairs["v"].to_numpy(np.int64), pairs["l"].to_numpy(np.int64))
    order = np.argsort(keys, kind="stable")
    pairs, keys = pairs.iloc[order].reset_index(drop=True), keys[order]
    if (keys[1:] == keys[:-1]).any():
        raise ValueError(f"{chain}: duplicate pair in pairs.parquet")
    nz_f, nz_t, nz_ts, total = _nonzero_rows(chain, dictionary)
    tp = {"d0": pairs["first_row_ts"].to_numpy(np.int64),
          "d1": pairs["first_tr_ts"].to_numpy(np.int64),
          "d2": pairs["first_tr_other_ts"].to_numpy(np.int64)}
    lab = {d: label_pairs(keys, t, nz_f, nz_t, nz_ts) for d, t in tp.items()}

    pipe = _pipeline_classes(chain, dictionary, keys)
    diff = int((pipe != lab["d0"]["code"]).sum())
    if diff:
        raise ValueError(f"{chain}: D0 on WP2a differs from the pipeline class in {diff} pairs")

    no_row = lab["d2"]["code"] == CLASSES.index("no_qualifying_row")
    n_tr = pairs["n_tr"].to_numpy() > 0
    s = {"chain": chain, "window_days": WINDOW_S // 86_400, "pairs": int(len(keys)),
         "attack_transfers_rows": int(total), "nonzero_rows": int(len(nz_ts)),
         "d0_reproduces_pipeline": True,
         **{d: class_counts(lab[d]["code"]) for d in ("d0", "d1", "d2")},
         "d2_not_attack": {"no_time_respecting_row": int((no_row & ~n_tr).sum()),
                           "only_victim_signed_or_self": int((no_row & n_tr).sum())},
         "transition_d0_to_d2": {
             CLASSES[a]: {CLASSES[b]: int(((lab["d0"]["code"] == a) &
                                           (lab["d2"]["code"] == b)).sum())
                          for b in range(len(CLASSES))} for a in range(1, len(CLASSES))}}
    s["d2_attack_pairs"] = int((~no_row).sum())
    d2v = pairs["v"].to_numpy()[~no_row]
    s["d2_victims"] = int(len(np.unique(d2v)))
    s["crosscheck_step4"] = _crosscheck_step4(chain, dictionary, keys, lab["d2"], tp["d2"])
    res = pd.DataFrame({"v": pairs["v"], "l": pairs["l"],
                        **{f"{d}_code": lab[d]["code"] for d in lab},
                        **{f"{d}_poison_ts": tp[d] for d in tp},
                        "d2_payout_ts": lab["d2"]["payout_ts"],
                        "d2_n_payouts": lab["d2"]["n_payouts"]})
    pq.write_table(pa.Table.from_pandas(res, preserve_index=False), out / "wp2b_pairs.parquet")
    (STACK_RESULTS / f"wp2b_{chain}.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def stage_capbound() -> dict:
    s = {"cap": "detect.UTILITY_CAP (256 in the detection runs; counterparties counted over the "
                "victim's whole history)", "chains": {}}
    for c in CAP_CHAINS:
        f = ROOT_RESULTS / f"{c}_detection.json"
        if not f.exists():
            raise FileNotFoundError(f)
        s["chains"][c] = cap_bound(json.loads(f.read_text()))
    s["sensitivity"] = {}
    for c, cap in CAP_SENSITIVITY.items():
        f = ROOT_RESULTS / f"{c}_detection.json"
        if not f.exists():
            raise FileNotFoundError(f)
        s["sensitivity"][c] = {"cap": cap, **cap_bound(json.loads(f.read_text())),
                               "poisoning_candidates": int(json.loads(f.read_text())[
                                   "poisoning_candidates"])}
    (STACK_RESULTS / "wp2b_capbound.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["label", "capbound"])
    ap.add_argument("chain", nargs="?", choices=CHAINS)
    a = ap.parse_args()
    if a.stage == "label":
        if not a.chain:
            ap.error("label needs a chain")
        print(json.dumps(stage_label(a.chain)))
    else:
        print(json.dumps(stage_capbound()))


if __name__ == "__main__":
    main()
