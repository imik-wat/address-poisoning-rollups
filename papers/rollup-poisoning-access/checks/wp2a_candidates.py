"""Time-respecting, signer-checked zero-type candidate set (plan WP2a).

Purpose
-------
The detection pipeline's candidate set (results/<chain>_ztt_candidates.csv) holds one row per (zero-value
V->L Transfer log, matched counterparty C), where C is a 4/4 lookalike of L among V's
counterparties over V's WHOLE history (analysis/src/history.py). This script asks, for every
row, two questions that the detection pipeline did not:
  time_respecting  V had a non-zero registry-token transfer with C (either direction, the
                   definition of history.py) strictly before the row's block time;
  victim_sent      the row's transaction was sent by V (tx.from == V), which an attacker
                   cannot do (plan section 2b, step 3).
and counts rows, attack pairs (V, L) and victims under three definitions:
  full      every row (the pipeline's candidate set; reproduced or the script raises);
  tr        rows with time_respecting;
  tr_other  rows with time_respecting, not victim_sent, and V != L (the candidate side of D2).

Stages (large intermediates in WORK, summaries in results/ of this tree)
  rows      candidates + stored transaction senders (data/raw/hypersync_tx, pulled for the
            operator-economics paper) -> WORK/<chain>/rows.parquet, addresses.npy, blocks.npy.
            Raises if a candidate transaction is missing or the counts differ from
            results/<chain>_labelling.json (candidates, attacks).
  contacts  one corpus scan: first legitimate contact of every (V, C) pair, and the time of
            every candidate block -> WORK/<chain>/contacts.parquet, block_ts.parquet.
  classify  flags, counts, and two cross-checks: the first contacts of the pairs relabelled in
            step 4 equal results/relabel_<chain>_contacts.csv; every row has a block time and
            a contact (C is a counterparty by construction) -> results/wp2a_<chain>.json,
            WORK/<chain>/pairs.parquet.

Representation: addresses are lower-case 40-character hex strings without 0x (numpy 'S40'),
mapped to exact integer ids by searchsorted on their sorted unique array; a (V, C) pair is the
exact uint64 key (min id << 32) | max id. No hashing, so no collisions.

Failure modes: raises on any missing input, transaction, block time or contact, and on any
count that disagrees with the pipeline's record. Never drops a row silently.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, MAIN, ROOT_RESULTS, STACK_RESULTS, WP2A_WORK  # noqa: E402

sys.path.insert(0, str(ANALYSIS))
from src import registry  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK
TXSTORE = MAIN / "data" / "raw" / "hypersync_tx"
ZERO_DATA = "0x" + "0" * 64
ERC20_DATA_HEXLEN = 66
TOPIC_PAD = "0x" + "0" * 24
SCAN_COLUMNS = ["address", "data", "topic1", "topic2", "block_number"]


# ----------------------------------------------------------------------------- pure helpers
def hex40(arr) -> np.ndarray:
    """'0x'-prefixed address strings (arrow or list) -> numpy 'S40', lower case."""
    a = pa.array(arr) if not isinstance(arr, (pa.Array, pa.ChunkedArray)) else arr
    s = pc.utf8_lower(pc.utf8_slice_codeunits(a, 2))
    out = np.asarray(s.to_numpy(zero_copy_only=False)).astype("S40")
    return out


def topic_addr(arr) -> np.ndarray:
    """32-byte topic strings ('0x' + 64 hex) -> numpy 'S40' of the address part."""
    s = pc.utf8_lower(pc.utf8_slice_codeunits(arr, 26, 66))
    return np.asarray(s.to_numpy(zero_copy_only=False)).astype("S40")


def ids_of(addrs: np.ndarray, dictionary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact ids of addrs in a sorted unique dictionary; returns (ids, found mask)."""
    pos = np.searchsorted(dictionary, addrs)
    pos = np.minimum(pos, len(dictionary) - 1)
    found = dictionary[pos] == addrs
    return pos.astype(np.int64), found


def pair_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo, hi = np.minimum(a, b).astype(np.uint64), np.maximum(a, b).astype(np.uint64)
    return (lo << np.uint64(32)) | hi


def in_sorted(x: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    if len(sorted_set) == 0:
        return np.zeros(len(x), dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_set, x), len(sorted_set) - 1)
    return sorted_set[pos] == x


def min_by_key(keys: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique keys with the minimum ts of each."""
    if len(keys) == 0:
        return keys, ts
    order = np.lexsort((ts, keys))
    k, t = keys[order], ts[order]
    first = np.ones(len(k), dtype=bool)
    first[1:] = k[1:] != k[:-1]
    return k[first], t[first]


def classify_rows(v: np.ndarray, lk: np.ndarray, sender_is_v: np.ndarray, row_ts: np.ndarray,
                  first_contact: np.ndarray) -> dict[str, np.ndarray]:
    """Row flags. first_contact: time of the first V<->C contact of the row (int64)."""
    tr = first_contact < row_ts
    return {"tr": tr, "tr_other": tr & ~sender_is_v & (v != lk)}


def count_def(v: np.ndarray, lk: np.ndarray, mask: np.ndarray) -> dict:
    pk = (v[mask].astype(np.uint64) << np.uint64(32)) | lk[mask].astype(np.uint64)
    return {"rows": int(mask.sum()), "attack_pairs": int(len(np.unique(pk))),
            "victims": int(len(np.unique(v[mask])))}


# ----------------------------------------------------------------------------- stage rows
def _txstore(chain: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted hex hashes (S64), their senders (S40) and blocks, from the stored pull."""
    files = sorted((TXSTORE / chain).glob("batch_*/transactions.parquet"))
    if not files:
        raise FileNotFoundError(f"no stored transactions for {chain} under {TXSTORE}")
    hs, fs, bs = [], [], []
    for f in files:
        t = pq.read_table(f, columns=["hash", "from", "block_number"])
        hs.extend(h.hex() for h in t.column("hash").to_pylist())
        fs.extend((x.hex() if x is not None else "") for x in t.column("from").to_pylist())
        bs.append(t.column("block_number").to_numpy())
    h = np.array(hs, dtype="S64")
    f_ = np.array(fs, dtype="S40")
    b = np.concatenate(bs).astype(np.uint64)
    order = np.argsort(h, kind="stable")
    h, f_, b = h[order], f_[order], b[order]
    if len(h) > 1 and (h[1:] == h[:-1]).any():
        raise ValueError(f"{chain}: duplicate hashes in the stored transactions")
    return h, f_, b


def stage_rows(chain: str) -> dict:
    out = WORK / chain
    out.mkdir(parents=True, exist_ok=True)
    th, tf, tb = _txstore(chain)
    src = ROOT_RESULTS / f"{chain}_ztt_candidates.csv"
    cols = ["tx_hash", "victim", "lookalike", "matched_counterparty"]
    opts = pacsv.ConvertOptions(include_columns=cols,
                                column_types={c: pa.string() for c in cols})
    reader = pacsv.open_csv(src, read_options=pacsv.ReadOptions(block_size=256 << 20),
                            convert_options=opts)
    V, L, C, TXI = [], [], [], []
    n = 0
    for batch in reader:
        h = np.asarray(pc.utf8_lower(pc.utf8_slice_codeunits(batch.column("tx_hash"), 2))
                       .to_numpy(zero_copy_only=False)).astype("S64")
        pos = np.minimum(np.searchsorted(th, h), len(th) - 1)
        miss = th[pos] != h
        if miss.any():
            raise ValueError(f"{chain}: {int(miss.sum())} candidate transactions not in the store, "
                             f"e.g. {h[miss][:3]}")
        TXI.append(pos.astype(np.uint32))
        V.append(hex40(batch.column("victim")))
        L.append(hex40(batch.column("lookalike")))
        C.append(hex40(batch.column("matched_counterparty")))
        n += batch.num_rows
        print(f"  {chain}: {n:,} candidate rows", file=sys.stderr, flush=True)
    V, L, C, TXI = (np.concatenate(x) for x in (V, L, C, TXI))
    dictionary = np.unique(np.concatenate([V, L, C, tf[np.unique(TXI)]]))
    if len(dictionary) >= 2 ** 32:
        raise OverflowError("more than 2**32 addresses")
    vi, _ = ids_of(V, dictionary)
    li, _ = ids_of(L, dictionary)
    ci, _ = ids_of(C, dictionary)
    si, sf = ids_of(tf[TXI], dictionary)
    sender_is_v = sf & (si == vi)
    rows = pa.table({"v": vi.astype(np.uint32), "l": li.astype(np.uint32),
                     "c": ci.astype(np.uint32), "block": tb[TXI],
                     "sender_is_v": sender_is_v,
                     "sender_is_l": sf & (si == li), "tx": TXI})
    pq.write_table(rows, out / "rows.parquet")
    np.save(out / "addresses.npy", dictionary)
    np.save(out / "blocks.npy", np.unique(tb[TXI]))
    lab = json.loads((ROOT_RESULTS / f"{chain}_labelling.json").read_text())
    full = count_def(vi, li, np.ones(len(vi), dtype=bool))
    if full["rows"] != lab["candidates"] or full["attack_pairs"] != lab["attacks"]:
        raise ValueError(f"{chain}: candidate rows / attack pairs {full['rows']} / "
                         f"{full['attack_pairs']} differ from the labelling record "
                         f"{lab['candidates']} / {lab['attacks']}")
    s = {"chain": chain, **full, "addresses": int(len(dictionary)),
         "distinct_tx": int(len(np.unique(TXI))), "rows_victim_sent": int(sender_is_v.sum()),
         "matches_labelling_record": True}
    (out / "rows.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


# ----------------------------------------------------------------------------- stage contacts
_W: dict = {}


def _init(work_dir: str, legit: list[str]):
    d = Path(work_dir)
    _W["dict"] = np.load(d / "addresses.npy", mmap_mode="r")
    _W["targets"] = np.load(d / "targets.npy", mmap_mode="r")
    _W["blocks"] = np.load(d / "blocks.npy", mmap_mode="r")
    vids = np.load(d / "victim_ids.npy")
    _W["vpad"] = pa.array([TOPIC_PAD + a.decode() for a in np.asarray(_W["dict"])[vids]])
    _W["legit"] = pa.array(sorted(legit))
    pa.set_cpu_count(1)


def _scan_chunk(chunk_dir: str):
    cd = Path(chunk_dir)
    dictionary, targets = _W["dict"], _W["targets"]
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    bnum = bl["number"].astype("uint64").to_numpy()
    bts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x)) \
        .astype("int64").to_numpy()
    order = np.argsort(bnum)
    bnum, bts = bnum[order], bts[order]
    cand = in_sorted(bnum, np.asarray(_W["blocks"]))
    blk_out = (bnum[cand], bts[cand])
    keys, tss = [], []
    pf = pq.ParquetFile(cd / "logs.parquet")
    for b in pf.iter_batches(columns=SCAN_COLUMNS, batch_size=2_000_000):
        m = pc.or_(pc.is_in(b.column("topic1"), value_set=_W["vpad"]),
                   pc.is_in(b.column("topic2"), value_set=_W["vpad"]))
        m = pc.and_(m, pc.is_in(b.column("address"), value_set=_W["legit"]))
        m = pc.and_(m, pc.equal(pc.utf8_length(b.column("data")), ERC20_DATA_HEXLEN))
        m = pc.and_(m, pc.not_equal(b.column("data"), ZERO_DATA))
        sub = b.filter(pc.fill_null(m, False))
        if not sub.num_rows:
            continue
        s_id, s_ok = ids_of(topic_addr(sub.column("topic1")), dictionary)
        r_id, r_ok = ids_of(topic_addr(sub.column("topic2")), dictionary)
        ok = s_ok & r_ok
        if not ok.any():
            continue
        k = pair_key(s_id[ok], r_id[ok])
        hit = in_sorted(k, targets)
        if not hit.any():
            continue
        blk = sub.column("block_number").to_numpy().astype(np.uint64)[ok][hit]
        pos = np.searchsorted(bnum, blk)
        pos = np.minimum(pos, len(bnum) - 1)
        if (bnum[pos] != blk).any():
            raise ValueError(f"{cd}: log block without a timestamp")
        keys.append(k[hit])
        tss.append(bts[pos])
    if keys:
        k, t = min_by_key(np.concatenate(keys), np.concatenate(tss))
    else:
        k, t = np.array([], dtype=np.uint64), np.array([], dtype=np.int64)
    return k, t, blk_out[0], blk_out[1]


def stage_contacts(chain: str, workers: int) -> dict:
    out = WORK / chain
    rows = pq.read_table(out / "rows.parquet", columns=["v", "c"])
    v = rows.column("v").to_numpy()
    c = rows.column("c").to_numpy()
    targets = np.unique(pair_key(v, c))
    np.save(out / "targets.npy", targets)
    np.save(out / "victim_ids.npy", np.unique(v))
    legit = ["0x" + a for a in registry.load_token_registry(chain).legit_addresses]
    chunks = [str(cd) for cd in sorted(corpus_glob(CORPUS, chain))
              if (cd / "logs.parquet").exists() and (cd / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    K, T, B, BT = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(str(out), legit)) as ex:
        for i, (k, t, b, bt) in enumerate(ex.map(_scan_chunk, chunks), 1):
            K.append(k); T.append(t); B.append(b); BT.append(bt)
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    k, t = min_by_key(np.concatenate(K), np.concatenate(T))
    pq.write_table(pa.table({"key": k, "first_contact": t}), out / "contacts.parquet")
    b, bt = min_by_key(np.concatenate(B), np.concatenate(BT))
    pq.write_table(pa.table({"block": b, "ts": bt}), out / "block_ts.parquet")
    s = {"chain": chain, "target_pairs": int(len(targets)), "pairs_with_contact": int(len(k)),
         "candidate_blocks": int(len(np.load(out / "blocks.npy"))),
         "blocks_with_time": int(len(b)), "chunks": len(chunks)}
    (out / "contacts.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


# ----------------------------------------------------------------------------- stage matches
def stage_matches(chain: str, workers: int) -> dict:
    """First contact of each victim with ANY address of each lookalike's display key."""
    import keymatch as km
    out = WORK / chain
    rows = pq.read_table(out / "rows.parquet", columns=["v", "l"])
    dictionary = np.load(out / "addresses.npy")
    v = rows.column("v").to_numpy()
    lk = rows.column("l").to_numpy()
    vu = np.unique(v)
    dkey = km.key32(dictionary)
    tk = km.target(np.searchsorted(vu, v), dkey[lk])
    targets = np.unique(tk)
    legit = ["0x" + a for a in registry.load_token_registry(chain).legit_addresses]
    tab = km.scan(chain, dictionary[vu], targets, legit, out, workers, "matches")
    tab["x1"] = tab["x1"].astype("S40")
    tab["x2"] = tab["x2"].where(tab["x2"].notna(), b"").astype("S40")
    pq.write_table(pa.Table.from_pandas(tab, preserve_index=False), out / "matches.parquet")
    s = {"chain": chain, "targets": int(len(targets)), "targets_with_match": int(len(tab))}
    (out / "matches.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


# ----------------------------------------------------------------------------- stage classify
def stage_classify(chain: str) -> dict:
    out = WORK / chain
    rows = pq.read_table(out / "rows.parquet").to_pandas()
    dictionary = np.load(out / "addresses.npy")
    ct = pq.read_table(out / "contacts.parquet").to_pandas()
    bt = pq.read_table(out / "block_ts.parquet").to_pandas()
    v, lk, c = (rows[x].to_numpy().astype(np.int64) for x in ("v", "l", "c"))
    key = pair_key(v, c)
    ck, cts = ct["key"].to_numpy(), ct["first_contact"].to_numpy()
    pos = np.minimum(np.searchsorted(ck, key), len(ck) - 1)
    has = ck[pos] == key
    if not has.all():
        raise ValueError(f"{chain}: {int((~has).sum())} candidate rows without any contact "
                         "between V and C (C should be a counterparty by construction)")
    first = cts[pos]
    bb, bts = bt["block"].to_numpy(), bt["ts"].to_numpy()
    blk = rows["block"].to_numpy()
    bpos = np.minimum(np.searchsorted(bb, blk), len(bb) - 1)
    if not (bb[bpos] == blk).all():
        raise ValueError(f"{chain}: candidate rows without a block time")
    row_ts = bts[bpos]
    sender_v = rows["sender_is_v"].to_numpy()
    fb = classify_rows(v, lk, sender_v, row_ts, first)
    any_first = any_match_first(out, dictionary, v, lk)
    never = any_first == np.iinfo(np.int64).max
    if never.any():
        raise ValueError(f"{chain}: {int(never.sum())} candidate rows have no 4/4 counterparty "
                         "other than L at any time; the detector flagged every row")
    f = classify_rows(v, lk, sender_v, row_ts, any_first)
    full = np.ones(len(v), dtype=bool)
    s = {"chain": chain, "match_rule": "any counterparty X != L with L's 4/4 display key",
         "full": count_def(v, lk, full), "tr": count_def(v, lk, f["tr"]),
         "tr_other": count_def(v, lk, f["tr_other"]),
         "best_match_only": {"tr": count_def(v, lk, fb["tr"]),
                             "tr_other": count_def(v, lk, fb["tr_other"])},
         "rows_victim_sent": int(rows["sender_is_v"].sum()),
         "rows_lookalike_sent": int(rows["sender_is_l"].sum()),
         "rows_self_pair": int((v == lk).sum())}
    s["crosscheck_step4"] = crosscheck_step4(chain, dictionary, key, first, v, c)
    big = np.iinfo(np.int64).max
    pairs = pd.DataFrame({"v": v.astype(np.uint32), "l": lk.astype(np.uint32),
                          "tr": f["tr"], "tr_other": f["tr_other"], "ts": row_ts,
                          "ts_tr": np.where(f["tr"], row_ts, big),
                          "ts_tr_other": np.where(f["tr_other"], row_ts, big)})
    g = pairs.groupby(["v", "l"], sort=False).agg(
        n_rows=("ts", "size"), first_row_ts=("ts", "min"), n_tr=("tr", "sum"),
        first_tr_ts=("ts_tr", "min"), n_tr_other=("tr_other", "sum"),
        first_tr_other_ts=("ts_tr_other", "min")).reset_index()
    pq.write_table(pa.Table.from_pandas(g, preserve_index=False), out / "pairs.parquet")
    (STACK_RESULTS / f"wp2a_{chain}.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def any_match_first(out: Path, dictionary: np.ndarray, v: np.ndarray, lk: np.ndarray) -> np.ndarray:
    """Per row: first contact of V with any X != L of L's display key (INF if none)."""
    import keymatch as km
    tab = pq.read_table(out / "matches.parquet").to_pandas()
    vu = np.unique(v)
    tk = km.target(np.searchsorted(vu, v), km.key32(dictionary)[lk])
    ttk = tab["tk"].to_numpy(np.uint64)
    order = np.argsort(ttk)
    ttk = ttk[order]
    pos = np.minimum(np.searchsorted(ttk, tk), max(len(ttk) - 1, 0))
    has = ttk[pos] == tk
    idx = order[pos]
    x1 = tab["x1"].to_numpy().astype("S40")[idx]
    x2 = tab["x2"].to_numpy().astype("S40")[idx]
    t1 = tab["t1"].to_numpy()[idx].astype(np.float64)
    t2 = tab["t2"].to_numpy()[idx].astype(np.float64)
    res = km.first_other_than(dictionary[lk], x1, t1, x2, t2)
    return np.where(has, res, km.INF)


def crosscheck_step4(chain: str, dictionary: np.ndarray, key: np.ndarray, first: np.ndarray,
                     v: np.ndarray, c: np.ndarray) -> dict:
    """First contacts of the step-4 pairs must equal those of relabel_<chain>_contacts.csv."""
    f = STACK_RESULTS / f"relabel_{chain}_contacts.csv"
    if not f.exists():
        return {"status": "no step-4 file"}
    ref = pd.read_csv(f, dtype={"victim": str, "counterparty": str})
    if ref.empty:
        return {"status": "step-4 file empty", "pairs": 0}
    rv, okv = ids_of(hex40(ref["victim"].tolist()), dictionary)
    rc, okc = ids_of(hex40(ref["counterparty"].tolist()), dictionary)
    if not (okv & okc).all():
        raise ValueError(f"{chain}: step-4 addresses missing from the candidate dictionary")
    rk = pair_key(rv, rc)
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], first[order]
    pos = np.minimum(np.searchsorted(ks, rk), len(ks) - 1)
    got = np.where(ks[pos] == rk, fs[pos], -1)
    want = ref["first_contact"].to_numpy()
    bad = int((got != want).sum())
    if bad:
        raise ValueError(f"{chain}: {bad} of {len(ref)} step-4 first contacts differ")
    return {"status": "identical", "pairs": int(len(ref))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["rows", "contacts", "matches", "classify", "all"])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stages = ["rows", "contacts", "matches", "classify"] if a.stage == "all" else [a.stage]
    for ch in a.chains:
        for stg in stages:
            r = {"rows": lambda: stage_rows(ch), "contacts": lambda: stage_contacts(ch, a.workers),
                 "matches": lambda: stage_matches(ch, a.workers),
                 "classify": lambda: stage_classify(ch)}[stg]()
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
