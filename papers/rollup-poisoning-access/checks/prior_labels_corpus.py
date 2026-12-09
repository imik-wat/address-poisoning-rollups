"""The success labels of Guan and Li (CCS 2024) and Tsuchiya et al. (USENIX Security 2025) on the corpus.

Purpose
-------
How the labels of the two published Ethereum studies count successes on this corpus, beside D0,
D1 and D2. Both labels are applied as their method sections state them
(quotes and page numbers in docs/WP11_PRIOR_LABELS.md), to zero-value lures only, with the
registry tokens as the authentic or legitimate tokens. The unit is the pair (V, L); a pair is a
success if at least one payment of V to L qualifies under the label.

GL  Guan and Li, sections 4.2, 4.3 and 5.3.1.
    lure       a zero-value V->L log whose transaction sender is not V (section 4.2);
    match      V sent some R != L, R != V, at least one whole token of a registry token in a
               block before the lure's block (a "legitimate transfer", amounts >= 1, sharing the
               from address, section 4.3.1), and R is similar to L: the first two and the last
               two hex characters are the same or similar (section 4.3.2: case-insensitive, and
               the pairs (0, d), (6, b), (8, b) are similar);
    sifting    the part of section 4.3.3 visible in this data: no non-zero registry-token
               transfer between V and L before the earliest matched lure;
    success    a non-zero registry-token payment V->L in a block not earlier than the earliest
               matched lure (section 5.3.1, condition 2; no end limit).
TS  Tsuchiya et al., section 4.1, steps 1 to 5.
    intended   V sent a non-zero amount of a registry stablecoin to R != L, and R and L share
               at least the first three and the last four hex characters (step 3, a >= 3, b >= 4);
    detection  a zero-value V->L log in a later block within 20 minutes of an intended transfer
               (step 2; 20 minutes instead of a block count);
    payoff     a non-zero registry-token payment V->L; confirmed if an intended transfer and a
               zero-value V->L log lie before it in that order (step 5, recheck over the full
               history); no signer check (stated by the authors), no end limit.

Not applied (each listed with the direction it would move the count): GL's check of L's whole
activity in 4.3.3 (would remove pairs), Ether payments (would add), the earliest lure of L to
any victim instead of to V (would add); TS's exclusion of victims prone to chance lookalikes
(appendix C, would remove), tiny and counterfeit-token poisoning transfers (would add). GL's
"transaction sender was targeted" is read as the token sender V.

Universe: every pair with a zero-value V->L registry-token log and a later non-zero V->L
payment, at every match level the detection records hold: level 4 (step-4 pairs, and the level-4
pairs with an earlier V<->L transfer, which D0 excludes), levels 2-3 (complete, WP3) and levels
0-1 (the WP3 row sample, weighted to an estimate). A success of either label needs such a pair.
Both labels are computed under the same utility cap as D0 to D2.

Stages (WORK/prior_labels/<chain>/)
  universe  the pairs -> universe.parquet
  scan      one corpus pass: every registry-token Transfer log sent by a universe victim that is
            non-zero, or zero-value to the pair's L -> victim_out.parquet; cross-checked against
            the step-4 and WP3 logs (raises on any difference)
  label     both labels per pair -> labels.parquet; results/prior_labels_corpus.json

Failure modes: raises on a missing input, a missing transaction of a zero-value log needed by
GL, a scan that disagrees with the pair logs, or a token without decimals.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, ROOT_RESULTS, STACK_RESULTS, corpus_glob  # noqa: E402
import pairlogs  # noqa: E402
import relabel_time_respecting as rt  # noqa: E402
import success_transactions as st  # noqa: E402
import wp3_recall as w3  # noqa: E402
from victim_families import STABLE_SYMBOLS  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402

sys.path.insert(0, str(ANALYSIS))
from src import registry  # noqa: E402

WORK = WP2A_WORK.parent / "prior_labels"
CHAINS = ("arbitrum-one", "optimism", "base")
OUT = STACK_RESULTS / "prior_labels_corpus.json"
ZERO_DATA = "0x" + "0" * 64
TOPIC_PAD = "0x" + "0" * 24
WINDOW_S = rt.WINDOW_S
TS_DETECT_S = 20 * 60
GL_MIN = 2                      # first two and last two characters (threshold 4)
TS_A, TS_B = 3, 4
GL_SIMILAR = {frozenset("0d"), frozenset("6b"), frozenset("8b")}
SUCCESS = "success"
SCAN_COLS = ["address", "data", "topic1", "topic2", "transaction_hash", "log_index", "block_number"]


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- pure helpers
def _h(a: str) -> str:
    a = a.lower()
    return a[2:] if a.startswith("0x") else a


def gl_char_similar(x: str, y: str) -> bool:
    return x == y or frozenset((x, y)) in GL_SIMILAR


def gl_similar(r: str, l_: str, k: int = GL_MIN) -> bool:
    """Guan and Li: the first k and the last k hex characters the same or similar."""
    r, l_ = _h(r), _h(l_)
    return all(gl_char_similar(r[i], l_[i]) and gl_char_similar(r[-1 - i], l_[-1 - i])
               for i in range(k))


def prefix_suffix(r: str, l_: str) -> tuple[int, int]:
    """Lengths of the common prefix and suffix of two addresses (hex after 0x, any case)."""
    r, l_ = _h(r), _h(l_)
    a = 0
    while a < 40 and r[a] == l_[a]:
        a += 1
    b = 0
    while b < 40 and r[-1 - b] == l_[-1 - b]:
        b += 1
    return a, b


def ts_similar(r: str, l_: str) -> bool:
    a, b = prefix_suffix(r, l_)
    return a >= TS_A and b >= TS_B


def gl_label(v: str, l_: str, refs: list[tuple[int, str]], lures: list[tuple[int, int, bool]],
             nonzero: list[tuple[int, int, str, float]]) -> dict:
    """Guan and Li on one pair.

    refs: (block, R) of V's outgoing transfers of at least one whole registry token.
    lures: (block, ts, sent_by_v) of the zero-value V->L logs.
    nonzero: (block, ts, direction 'out'|'back', usd) of the non-zero V<->L registry transfers.
    """
    cand = sorted((b, t) for b, t, by_v in lures if not by_v)
    if v == l_ or not cand:
        return {"class": "no_suspicious_lure"}
    sim = sorted(b for b, r in refs if r != l_ and r != v and gl_similar(r, l_))
    matched = [(b, t) for b, t in cand if sim and sim[0] < b]
    if not matched:
        return {"class": "no_match"}
    b1, t1 = matched[0]
    if any(b < b1 for b, _, _, _ in nonzero):
        return {"class": "prior_transfer", "lure_ts": t1}
    pays = [(b, t, u) for b, t, d, u in nonzero if d == "out" and b >= b1]
    if not pays:
        return {"class": "attempt", "lure_ts": t1}
    w = [p for p in pays if t1 < p[1] <= t1 + WINDOW_S]
    return {"class": SUCCESS, "lure_ts": t1, "payments": len(pays),
            "usd": float(sum(u for _, _, u in pays)),
            "within_30d": bool(w), "usd_30d": float(sum(u for _, _, u in w))}


def ts_label(l_: str, intended: list[tuple[int, int, str]], zeros: list[tuple[int, int]],
             pays: list[tuple[int, int, float]]) -> dict:
    """Tsuchiya et al. on one pair.

    intended: (block, ts, R) of V's non-zero stablecoin transfers. zeros: (block, ts) of the
    zero-value V->L logs. pays: (block, ts, usd) of the non-zero V->L registry payments.
    """
    it = sorted((b, t) for b, t, r in intended if r != l_ and ts_similar(r, l_))
    if not it or not zeros:
        return {"class": "no_intended_transfer" if not it else "no_lure"}
    zs = sorted(zeros)
    detected = any(zb > ib and zt - itt <= TS_DETECT_S for ib, itt in it for zb, zt in zs)
    if not detected:
        return {"class": "not_detected"}
    first_i = it[0][0]
    after_i = [(zb, zt) for zb, zt in zs if zb > first_i]
    if not after_i:
        return {"class": "attempt"}
    z1, z1t = after_i[0]                  # earliest lure after some intended transfer
    conf = [(b, t, u) for b, t, u in pays if b > z1]
    if not conf:
        return {"class": "attempt", "lure_ts": z1t}
    w = [p for p in conf if z1t < p[1] <= z1t + WINDOW_S]
    return {"class": SUCCESS, "lure_ts": z1t, "payments": len(conf),
            "usd": float(sum(u for _, _, u in conf)),
            "within_30d": bool(w), "usd_30d": float(sum(u for _, _, u in w))}


# ----------------------------------------------------------------------------- universe
def l4_known_later_payment(chain: str) -> set[tuple[str, str]]:
    """Level-4 pairs D0 excludes as known counterparties that have a payment after the first
    zero-value log (the step-4 prefilter, without its exclusion)."""
    opts = pacsv.ConvertOptions(column_types={"sender": pa.string(), "receiver": pa.string(),
                                              "is_zero": pa.bool_(), "ts": pa.int64()},
                                include_columns=["sender", "receiver", "is_zero", "ts"])
    rd = pacsv.open_csv(ROOT_RESULTS / f"{chain}_attack_transfers.csv",
                        read_options=pacsv.ReadOptions(block_size=256 << 20), convert_options=opts)
    parts, n = [], 0
    for b in rd:
        n += b.num_rows
        parts.append(pa.Table.from_batches([b]).group_by(["sender", "receiver", "is_zero"])
                     .aggregate([("ts", "min"), ("ts", "max")]))
        print(f"  {chain}: {n:,} attack_transfers rows", file=sys.stderr, flush=True)
    agg = pa.concat_tables(parts).group_by(["sender", "receiver", "is_zero"]).aggregate(
        [("ts_min", "min"), ("ts_max", "max")]).to_pandas()
    agg = agg.rename(columns={"ts_min_min": "ts_min", "ts_max_max": "ts_max"})
    cand = rt.candidate_pairs(agg)
    known, kept = set(), set()
    for part in pd.read_csv(ROOT_RESULTS / f"{chain}_labelled_direct.csv",
                            usecols=["victim", "lookalike", "class"], dtype=str, chunksize=2_000_000):
        for v, lk, c in part.itertuples(index=False):
            if (v, lk) in cand:
                (known if c == "known_counterparty" else kept).add((v, lk))
    step4 = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_pairs.csv", dtype=str)
    if kept != set(zip(step4["victim"], step4["lookalike"])):
        raise ValueError(f"{chain}: the prefilter does not reproduce the step-4 pairs")
    return known


def stage_universe(chain: str) -> dict:
    step4 = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_pairs.csv", dtype=str)
    known = l4_known_later_payment(chain)
    lab = pd.read_parquet(WP2A_WORK.parent / "wp3" / chain / "labels.parquet")
    lab = lab[lab["d0"] != "no_later_payment"]
    u = pd.concat([
        pd.DataFrame({"victim": step4["victim"], "lookalike": step4["lookalike"], "source": "l4",
                      "level": 4, "zero_rows": 0}),
        pd.DataFrame({"victim": [v for v, _ in sorted(known)],
                      "lookalike": [lk for _, lk in sorted(known)], "source": "l4_known",
                      "level": 4, "zero_rows": 0}),
        pd.DataFrame({"victim": lab["victim"], "lookalike": lab["lookalike"], "source": "wp3",
                      "level": lab["level"].astype(int), "zero_rows": lab["zero_rows"].astype(int)}),
    ], ignore_index=True)
    if u.duplicated(["victim", "lookalike"]).any():
        raise ValueError(f"{chain}: a pair appears in two sources")
    u.to_parquet(_dir(chain) / "universe.parquet", index=False)
    s = {"pairs": {k: int(v) for k, v in u["source"].value_counts().items()},
         "wp3_by_level": {str(k): int(v) for k, v in u[u.source == "wp3"]["level"]
                          .value_counts().sort_index().items()},
         "victims": int(u["victim"].nunique())}
    (_dir(chain) / "universe.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


# ----------------------------------------------------------------------------- scan
_W: dict = {}
GL_NORM = (("d", "0"), ("8", "6"), ("b", "6"))   # a superset of GL similarity (6 and 8 merged)


def gl_key(addr: str) -> str:
    """First two and last two hex characters with similar characters merged (a prefilter: every
    GL-similar pair has equal keys; equal keys are rechecked with gl_similar)."""
    s = _h(addr)
    s = s[:2] + s[-2:]
    for a, b in GL_NORM:
        s = s.replace(a, b)
    return s


def ts_key(addr: str) -> str:
    s = _h(addr)
    return s[:TS_A] + s[-TS_B:]


def _init(vpad: list[str], keys: list[str], legit: list[str], glk: list[str], tsk: list[str]):
    _W["vpad"] = pa.array(vpad)
    _W["keys"] = pa.array(keys)
    _W["legit"] = pa.array(legit)
    _W["glk"] = pa.array(glk)
    _W["tsk"] = pa.array(tsk)
    pa.set_cpu_count(1)


def _arrow_keys(topic1, topic2):
    """(victim topic + GL key of the receiver, victim topic + TS key of the receiver)."""
    rec = pc.utf8_lower(pc.utf8_slice_codeunits(topic2, 26, 66))
    g = pc.binary_join_element_wise(pc.utf8_slice_codeunits(rec, 0, 2),
                                    pc.utf8_slice_codeunits(rec, 38, 40), "")
    for a, b in GL_NORM:
        g = pc.replace_substring(g, a, b)
    t = pc.binary_join_element_wise(pc.utf8_slice_codeunits(rec, 0, TS_A),
                                    pc.utf8_slice_codeunits(rec, 40 - TS_B, 40), "")
    v = pc.utf8_lower(topic1)
    return pc.binary_join_element_wise(v, g, ""), pc.binary_join_element_wise(v, t, "")


def _scan_chunk(chunk_dir: str) -> pd.DataFrame:
    cd = Path(chunk_dir)
    parts = []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(columns=SCAN_COLS,
                                                             batch_size=2_000_000):
        m = pc.and_(pc.is_in(b.column("topic1"), value_set=_W["vpad"]),
                    pc.is_in(b.column("address"), value_set=_W["legit"]))
        m = pc.and_(m, pc.equal(pc.utf8_length(b.column("data")), st.ERC20_DATA_HEXLEN))
        sub = b.filter(pc.fill_null(m, False))
        if not sub.num_rows:
            continue
        zero = pc.equal(pc.utf8_lower(sub.column("data")), ZERO_DATA)
        k = pc.binary_join_element_wise(sub.column("topic1"), sub.column("topic2"), "")
        gk, tk = _arrow_keys(sub.column("topic1"), sub.column("topic2"))
        similar = pc.or_(pc.is_in(gk, value_set=_W["glk"]), pc.is_in(tk, value_set=_W["tsk"]))
        keep = pc.or_(pc.and_(pc.invert(zero), similar), pc.is_in(k, value_set=_W["keys"]))
        sub = sub.filter(pc.fill_null(keep, False))
        if sub.num_rows:
            parts.append(sub.to_pandas())
    if not parts:
        return pd.DataFrame(columns=SCAN_COLS + ["ts"])
    df = pd.concat(parts, ignore_index=True)
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    ts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x))
    bmap = dict(zip(bl["number"].astype("uint64"), ts.astype("int64")))
    df["ts"] = [bmap[int(x)] for x in df["block_number"]]
    return df


def stage_scan(chain: str, workers: int) -> dict:
    u = pd.read_parquet(_dir(chain) / "universe.parquet")
    vpad = sorted({TOPIC_PAD + _h(v) for v in u["victim"]})
    keys = sorted({TOPIC_PAD + _h(v) + TOPIC_PAD + _h(lk)
                   for v, lk in zip(u["victim"], u["lookalike"])})
    legit = sorted("0x" + a for a in registry.load_token_registry(chain).legit_addresses)
    glk = sorted({TOPIC_PAD + _h(v) + gl_key(lk) for v, lk in zip(u["victim"], u["lookalike"])})
    tsk = sorted({TOPIC_PAD + _h(v) + ts_key(lk) for v, lk in zip(u["victim"], u["lookalike"])})
    chunks = [str(c) for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    parts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(vpad, keys, legit, glk, tsk)) as ex:
        for i, part in enumerate(ex.map(_scan_chunk, chunks), 1):
            parts.append(part)
            print(f"  {chain}: chunk {i}/{len(chunks)}, {sum(len(p) for p in parts):,} rows",
                  file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = pd.DataFrame({"sender": "0x" + df["topic1"].str[-40:].str.lower(),
                       "receiver": "0x" + df["topic2"].str[-40:].str.lower(),
                       "token": df["address"].str.lower(), "data": df["data"].str.lower(),
                       "tx_hash": df["transaction_hash"].str.lower(),
                       "log_index": df["log_index"].astype("int64"),
                       "block_number": df["block_number"].astype("int64"),
                       "ts": df["ts"].astype("int64")})
    df.to_parquet(_dir(chain) / "victim_out.parquet", index=False)
    s = {"rows": int(len(df)), "zero_rows": int((df["data"] == ZERO_DATA).sum()),
         "chunks": len(chunks), "crosscheck": crosscheck(chain, u, df)}
    (_dir(chain) / "scan.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


def _rowset(df: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(df["tx_hash"].str.lower(), df["log_index"].astype(int)))


def crosscheck(chain: str, u: pd.DataFrame, scan: pd.DataFrame) -> dict:
    """V->L rows of the scan must equal those of the step-4 and WP3 pair logs."""
    out = {}
    srcs = {"l4": pd.read_csv(STACK_RESULTS / f"relabel_{chain}_logs.csv"),
            "wp3": pd.read_parquet(WP2A_WORK.parent / "wp3" / chain / "logs.parquet")}
    for name, logs in srcs.items():
        pairs = set(zip(u.loc[u.source == name, "victim"], u.loc[u.source == name, "lookalike"]))
        mine = scan[pd.MultiIndex.from_arrays([scan["sender"], scan["receiver"]]).isin(pairs)]
        ref = logs[pd.MultiIndex.from_arrays([logs["sender"], logs["receiver"]]).isin(pairs)]
        a, b = _rowset(mine), _rowset(ref)
        if a != b:
            raise ValueError(f"{chain}/{name}: scan and pair logs differ ({len(a - b)} rows only "
                             f"in the scan, {len(b - a)} only in the pair logs)")
        out[name] = {"pairs": len(pairs), "v_to_l_rows": len(a), "status": "identical"}
    return out


# ----------------------------------------------------------------------------- label
def _usd_fn(chain: str):
    reg = json.loads((ANALYSIS / "config" / "tokens.json").read_text())["chains"][chain]
    dec = json.loads((ANALYSIS / "config" / "token_decimals.json").read_text())[chain]
    sym = {k.lower(): str(v.get("symbol", "")).upper() for k, v in reg.items()}
    dec = {k.lower(): int(v["decimals"] if isinstance(v, dict) else v) for k, v in dec.items()}
    missing = set(sym) - set(dec)
    if missing:
        raise ValueError(f"{chain}: no decimals for {sorted(missing)}")
    stable = {t for t, s in sym.items() if s in STABLE_SYMBOLS}
    return sym, dec, stable


def stage_label(chain: str, seed: int = w3.SEED) -> dict:
    d = _dir(chain)
    u = pd.read_parquet(d / "universe.parquet")
    scan = pd.read_parquet(d / "victim_out.parquet")
    sym, dec, stable = _usd_fn(chain)
    amount = np.array([int(x, 16) for x in scan["data"]], dtype=object)
    scan["whole"] = [a >= 10 ** dec[t] for a, t in zip(amount, scan["token"])]
    scan["is_stable"] = scan["token"].isin(stable)
    scan["usd"] = [float(a) / 10 ** dec[t] if s else 0.0
                   for a, t, s in zip(amount, scan["token"], scan["is_stable"])]
    scan["zero"] = scan["data"] == ZERO_DATA
    allp = set(zip(u["victim"], u["lookalike"]))
    nzs = scan[~scan["zero"]]
    # per victim: earliest block of a whole-token transfer to each R (GL), and every stablecoin
    # transfer to each R (TS)
    whole = nzs[nzs["whole"]].groupby(["sender", "receiver"])["block_number"].min()
    gl_refs: dict[str, list] = {}
    for (v, r), b in whole.items():
        gl_refs.setdefault(v, []).append((int(b), r))
    ts_int: dict[str, dict] = {}
    for (v, r), g in nzs[nzs["is_stable"]].groupby(["sender", "receiver"]):
        ts_int.setdefault(v, {})[r] = list(zip(g["block_number"].astype(int), g["ts"].astype(int)))
    inpair = pd.MultiIndex.from_arrays([scan["sender"], scan["receiver"]]).isin(allp)
    vl = {k: g for k, g in scan[inpair].groupby(["sender", "receiver"])}

    # returns (L->V) and signers, from the pair logs
    logs4 = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_logs.csv")
    logs3 = pd.read_parquet(WP2A_WORK.parent / "wp3" / chain / "logs.parquet")
    src_pairs = {k: set(zip(g["victim"], g["lookalike"])) for k, g in u.groupby("source")}
    grp = {"l4": pairlogs.by_pair(logs4, src_pairs.get("l4", set())),
           "wp3": pairlogs.by_pair(logs3, src_pairs.get("wp3", set()))}
    tx_from = {}
    for f in (STACK_RESULTS / f"relabel_{chain}_txs.parquet",
              WP2A_WORK.parent / "wp3" / chain / "txs.parquet"):
        t = pq.read_table(f, columns=["hash", "from"]).to_pandas()
        tx_from.update({st.hex_of(h): st.hex_of(x) for h, x in zip(t["hash"], t["from"])})

    rel = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    dcls = {(v, lk): (a, b, c) for v, lk, a, b, c in
            rel[["victim", "lookalike", "d0_class", "d1_class", "d2_class"]].itertuples(index=False)}
    w3lab = pd.read_parquet(WP2A_WORK.parent / "wp3" / chain / "labels.parquet")
    w3d2 = {(v, lk): x for v, lk, x in w3lab[["victim", "lookalike", "d2"]].itertuples(index=False)}

    rows = []
    empty = scan.iloc[:0]
    for v, lk, src, lvl, zr in u[["victim", "lookalike", "source", "level", "zero_rows"]] \
            .itertuples(index=False):
        g = vl.get((v, lk), empty)
        zg, pg = g[g["zero"]], g[~g["zero"]]
        refs = gl_refs.get(v, [])
        intended = [(b, t, r) for r, lst in ts_int.get(v, {}).items() if ts_similar(r, lk)
                    for b, t in lst]
        row = {"victim": v, "lookalike": lk, "source": src, "level": int(lvl), "zero_rows": int(zr)}
        if src == "l4_known":
            row["gl"] = {"class": "prior_transfer"}           # known before the first zero-value log
        else:
            lures = []
            for h, b, t in zip(zg["tx_hash"], zg["block_number"], zg["ts"]):
                if h not in tx_from:
                    raise KeyError(f"{chain}: transaction {h} missing")
                lures.append((int(b), int(t), tx_from[h] == v))
            pl = grp[src].get((v, lk))
            if pl is None:
                raise ValueError(f"{chain}: no pair logs for ({v}, {lk})")
            nz = pl[pl["kind"].isin(["payout", "return"])]
            usd_map = dict(zip(zip(pg["tx_hash"], pg["log_index"]), pg["usd"]))
            nonzero = [(int(b), int(t), "out" if k == "payout" else "back",
                        usd_map.get((h.lower(), int(li)), 0.0))
                       for b, t, k, h, li in zip(nz["block_number"], nz["ts"], nz["kind"],
                                                 nz["tx_hash"], nz["log_index"])]
            row["gl"] = gl_label(v, lk, refs, lures, nonzero)
        row["ts"] = ts_label(lk, intended,
                             list(zip(zg["block_number"].astype(int), zg["ts"].astype(int))),
                             list(zip(pg["block_number"].astype(int), pg["ts"].astype(int), pg["usd"])))
        dc = dcls.get((v, lk))
        row["d0"], row["d1"], row["d2"] = dc if dc else ((("known_counterparty",) * 3)
                                                          if src == "l4_known" else (None,) * 3)
        row["wp3_d2"] = w3d2.get((v, lk))
        rows.append(row)
    df = pd.DataFrame(rows)
    flat = pd.DataFrame({
        "victim": df["victim"], "lookalike": df["lookalike"], "source": df["source"],
        "level": df["level"], "zero_rows": df["zero_rows"],
        "gl_class": [x["class"] for x in df["gl"]], "gl_usd": [x.get("usd", 0.0) for x in df["gl"]],
        "gl_within_30d": [x.get("within_30d", False) for x in df["gl"]],
        "gl_usd_30d": [x.get("usd_30d", 0.0) for x in df["gl"]],
        "ts_class": [x["class"] for x in df["ts"]], "ts_usd": [x.get("usd", 0.0) for x in df["ts"]],
        "ts_within_30d": [x.get("within_30d", False) for x in df["ts"]],
        "ts_usd_30d": [x.get("usd_30d", 0.0) for x in df["ts"]],
        "d0": df["d0"], "d1": df["d1"], "d2": df["d2"], "wp3_d2": df["wp3_d2"]})
    flat.to_parquet(d / "labels.parquet", index=False)
    pj = json.loads((WP2A_WORK.parent / "wp3" / chain / "pairs.json").read_text())
    frac = {int(k): v for k, v in pj["sampling_fraction"].items()}
    return summarise(flat, frac, np.random.default_rng(seed))


def summarise(f: pd.DataFrame, frac: dict, rng) -> dict:
    """Counts on the census (levels 2-4) and estimates for levels 0-1 (row sample)."""
    cen, low = f[f["level"] >= 2], f[f["level"] < 2]
    out = {}
    for lab in ("gl", "ts"):
        s = cen[cen[f"{lab}_class"] == SUCCESS]
        blk = {"classes": {k: int(v) for k, v in cen[f"{lab}_class"].value_counts().items()},
               "successes": int(len(s)), "stable_usd": round(float(s[f"{lab}_usd"].sum()), 2),
               "successes_level4": int((s["level"] == 4).sum()),
               "successes_levels_2_3": int((s["level"] < 4).sum()),
               "in_d0": int((s["d0"] == "poisoning_success").sum()),
               "in_d1": int((s["d1"] == "poisoning_success").sum()),
               "in_d2": int((s["d2"] == "poisoning_success").sum()),
               "levels_2_3_in_wp3_d2": int(((s["level"] < 4) & (s["wp3_d2"] == "poisoning_success")).sum()),
               "by_source": {k: int(v) for k, v in s["source"].value_counts().items()}}
        d2 = cen[cen["d2"] == "poisoning_success"]
        blk["d2_not_in_label"] = int((d2[f"{lab}_class"] != SUCCESS).sum())
        blk["d2_not_in_label_classes"] = {k: int(v) for k, v in
                                          d2.loc[d2[f"{lab}_class"] != SUCCESS, f"{lab}_class"]
                                          .value_counts().items()}
        w = s[s[f"{lab}_within_30d"]]
        blk["successes_within_30d"] = int(len(w))
        blk["stable_usd_30d"] = round(float(w[f"{lab}_usd_30d"].sum()), 2)
        blk["within_30d_in_d2"] = int((w["d2"] == "poisoning_success").sum())
        nd = w[w["d2"] != "poisoning_success"]
        blk["within_30d_not_d2"] = {
            "levels_2_3": int((nd["level"] < 4).sum()),
            "level4_by_d2_class": {k: int(v) for k, v in
                                   nd.loc[nd["level"] == 4, "d2"].fillna("none").value_counts().items()}}
        pos = (low[f"{lab}_class"] == SUCCESS).to_numpy()
        blk["levels_0_1"] = w3.ht_estimate(low["zero_rows"].to_numpy(dtype=float),
                                           low["level"].map(frac).to_numpy(dtype=float), pos, rng) \
            if len(low) else None
        out[lab] = blk
    return out


def stage_report(chains) -> dict:
    res = json.loads(OUT.read_text()) if OUT.exists() else {"chains": {}}
    res.update({"labels": {"gl": "Guan and Li, CCS 2024, sections 4.2, 4.3.1-4.3.2, 5.3.1",
                           "ts": "Tsuchiya et al., USENIX Security 2025, section 4.1 steps 1-5"},
                "quotes": "docs/WP11_PRIOR_LABELS.md", "seed": w3.SEED, "bootstrap": w3.BOOT,
                "stated_choices": __doc__.split("Not applied")[0].split("Purpose")[1].strip()})
    for c in chains:
        res["chains"][c] = {"universe": json.loads((_dir(c) / "universe.json").read_text()),
                            "scan": json.loads((_dir(c) / "scan.json").read_text()),
                            **stage_label(c)}
        print(json.dumps({c: {k: res["chains"][c][k] for k in ("gl", "ts")}}, indent=1), flush=True)
    done = [c for c in CHAINS if c in res["chains"]]
    res["pooled"] = {lab: {k: sum(res["chains"][c][lab][k] for c in done)
                           for k in ("successes", "successes_level4", "successes_levels_2_3",
                                     "in_d0", "in_d1", "in_d2", "d2_not_in_label",
                                     "successes_within_30d", "within_30d_in_d2")}
                     for lab in ("gl", "ts")}
    for lab in ("gl", "ts"):
        for k in ("stable_usd", "stable_usd_30d"):
            res["pooled"][lab][k] = round(sum(res["chains"][c][lab][k] for c in done), 2)
    res["pooled"]["chains"] = done
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["universe", "scan", "label", "all"])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    for c in a.chains:
        if a.stage in ("universe", "all"):
            print(json.dumps(stage_universe(c), indent=1), flush=True)
        if a.stage in ("scan", "all"):
            print(json.dumps(stage_scan(c, a.workers), indent=1), flush=True)
    if a.stage in ("label", "all"):
        stage_report(a.chains)
    return 0


if __name__ == "__main__":
    sys.exit(main())
