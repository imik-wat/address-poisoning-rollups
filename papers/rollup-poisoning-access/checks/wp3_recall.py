"""WP3, first step: recall of the 4/4 rule on the corrected label (docs/WP3_DESIGN.md).

Purpose
-------
The D2 definition (poison not signed by V, V != r, a counterparty X != r of r's displayed form
contacted before the poison, no prior non-zero V <-> r transfer, a non-zero V -> r payment within
30 days) carried to the pairs the rule rejects (levels 2 and 3, a complete census in the feature
files) and, without the match condition, to the 1% sample of levels 0-1. Recall of the 4/4 rule
= D2 successes (step 4) / (D2 successes + outcome-positive pairs at levels 2-3).

Stages (each writes WORK/wp3/<chain>/<stage>.*; `all` runs them in order)
  pairs     results/<chain>_features.csv -> pairs.parquet (L 2-3 every pair, L 0-1 sampled pairs)
  logs      registry Transfer logs between V and r of every pair (step-4 scanner) -> logs.parquet
  tx        signers of the zero-value rows of pairs with a later V -> r payment -> txs.parquet
  contacts  first legitimate contact of each such L 2-3 victim with every counterparty
            -> contacts.parquet
  label     D0 (validation), D2 at L 2-3, D2 without match at L 0-1 -> labels.parquet
  report    results/wp3_recall.json (pooled over the chains run)

Failure modes: raises if the D0 counts at L 2-3 differ from the old outcome detector, on a missing
transaction, on a sampled pair without a zero-value row in the logs, or on a missing input.
"""
from __future__ import annotations

import argparse
import json
import math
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
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
import keymatch as km  # noqa: E402
import pairlogs  # noqa: E402
import relabel_time_respecting as rt  # noqa: E402
import success_transactions as st  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK.parent / "wp3"
CHAINS = ("arbitrum-one", "optimism", "base")
WINDOW_S = rt.WINDOW_S
SEED = 20261202
BOOT = 2000
Z95 = 1.959963984540054
OLD_D0 = {"arbitrum-one": {0: 1472, 1: 116, 2: 11, 3: 124},     # results/<chain>_behavioural.json
          "optimism": {0: 354, 1: 25, 2: 5, 3: 25},
          "base": {0: 910, 1: 76, 2: 36, 3: 160}}
RULES = {"a4b4": lambda a, b: (a >= 4) & (b >= 4),
         "a3b4": lambda a, b: (a >= 3) & (b >= 4),
         "L3": lambda a, b: np.minimum(a, b) >= 3}


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- pure helpers
def key_w(addrs: np.ndarray, w: int) -> np.ndarray:
    """'S40' hex -> int of the first w and last w hex characters (w <= 4)."""
    if not 1 <= w <= 4:
        raise ValueError("width must be 1 to 4")
    b = km._NIB[km._bytes(np.asarray(addrs, dtype="S40"))]
    if (b == 255).any():
        raise ValueError("non-hex character in an address")
    cols = np.concatenate([b[:, :w], b[:, 40 - w:]], axis=1).astype(np.uint32)
    out = np.zeros(len(cols), dtype=np.uint32)
    for j in range(2 * w):
        out = (out << np.uint32(4)) | cols[:, j]
    return out


def first_match_time(victim: str, r: str, w: int, contacts: pd.DataFrame) -> float | None:
    """Earliest first contact of V with an X != r sharing r's width-w key (None if none).

    contacts: rows of this victim only, columns x ('S40' without 0x), ts.
    """
    if contacts.empty:
        return None
    rx = np.array([r[2:]], dtype="S40")
    xs = contacts["x"].to_numpy().astype("S40")
    m = (key_w(xs, w) == key_w(rx, w)[0]) & (xs != rx[0])
    return float(contacts["ts"].to_numpy()[m].min()) if m.any() else None


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p, d = k / n, 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def cluster_boot(caught: np.ndarray, cluster: np.ndarray, rng: np.random.Generator) -> list[float]:
    """95% percentile interval of recall = mean(caught), resampling clusters with replacement."""
    ids, inv = np.unique(cluster, return_inverse=True)
    k = np.bincount(inv, weights=caught.astype(float))
    n = np.bincount(inv).astype(float)
    reps = []
    for _ in range(BOOT):
        s = rng.integers(0, len(ids), len(ids))
        reps.append(k[s].sum() / n[s].sum())
    return [round(float(np.quantile(reps, 0.025)), 6), round(float(np.quantile(reps, 0.975)), 6)]


def ht_estimate(m: np.ndarray, f: np.ndarray, positive: np.ndarray,
                rng: np.random.Generator) -> dict:
    """Horvitz-Thompson count of positive pairs from a row sample (pair inclusion 1-(1-f)^m)."""
    pi = 1 - (1 - f) ** m
    if (pi <= 0).any():
        raise ValueError("a sampled pair with zero inclusion probability")
    w = positive / pi
    reps = [w[rng.integers(0, len(w), len(w))].sum() for _ in range(BOOT)]
    return {"sampled_pairs": int(len(m)), "positive_in_sample": int(positive.sum()),
            "estimate": round(float(w.sum()), 1),
            "ci95": [round(float(np.quantile(reps, 0.025)), 1),
                     round(float(np.quantile(reps, 0.975)), 1)]}


# ----------------------------------------------------------------------------- stages
def stage_pairs(chain: str) -> dict:
    cols = ["victim", "lookalike", "best_level", "sim_prefix", "sim_suffix"]
    opts = pacsv.ConvertOptions(include_columns=cols, column_types={
        "victim": pa.string(), "lookalike": pa.string(), "best_level": pa.int8(),
        "sim_prefix": pa.int8(), "sim_suffix": pa.int8()})
    rd = pacsv.open_csv(ROOT_RESULTS / f"{chain}_features.csv",
                        read_options=pacsv.ReadOptions(block_size=256 << 20), convert_options=opts)
    parts, rows_low = [], {0: 0, 1: 0}
    for b in rd:
        t = pa.Table.from_batches([b])
        lv = t["best_level"]
        for k in (0, 1):
            rows_low[k] += int(pc.sum(pc.equal(lv, k)).as_py() or 0)
        parts.append(t.filter(pc.less_equal(lv, 3)).group_by(["victim", "lookalike"]).aggregate(
            [("best_level", "max"), ("sim_prefix", "max"), ("sim_suffix", "max")]))
    p = pa.concat_tables(parts).group_by(["victim", "lookalike"]).aggregate(
        [("best_level_max", "max"), ("sim_prefix_max", "max"), ("sim_suffix_max", "max")])
    df = pd.DataFrame({"victim": p["victim"].to_numpy(zero_copy_only=False),
                       "lookalike": p["lookalike"].to_numpy(zero_copy_only=False),
                       "level": p["best_level_max_max"].to_numpy(),
                       "a": p["sim_prefix_max_max"].to_numpy(),
                       "b": p["sim_suffix_max_max"].to_numpy()})
    hist = {int(k): int(v) for k, v in json.loads((ROOT_RESULTS / f"{chain}_detection.json")
                                                  .read_text())["best_match_level_histogram"].items()}
    frac = {k: rows_low[k] / hist[k] for k in (0, 1)}
    df.to_parquet(_dir(chain) / "pairs.parquet", index=False)
    s = {"pairs_by_level": {str(k): int(v) for k, v in df["level"].value_counts().sort_index()
                            .items()},
         "sampled_rows_levels_0_1": rows_low, "sampling_fraction": frac}
    (_dir(chain) / "pairs.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


def stage_logs(chain: str, workers: int) -> dict:
    df = pd.read_parquet(_dir(chain) / "pairs.parquet", columns=["victim", "lookalike"])
    pairs = set(zip(df["victim"], df["lookalike"]))
    padded = {st.pad(a) for p in pairs for a in p}
    legit = {"0x" + a for a in st.registry.load_token_registry(chain).legit_addresses}
    chunks = [c for c in sorted(corpus_glob(st.CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(st._scan_chunk, [(str(c), padded, legit, pairs)
                                                         for c in chunks]), 1):
            rows.extend(part)
            print(f"  {chain}: logs chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    out = pd.DataFrame(rows, columns=["sender", "receiver", "token", "data", "tx_hash",
                                      "log_index", "block_number", "ts", "kind"])
    out.to_parquet(_dir(chain) / "logs.parquet", index=False)
    return {"logs": int(len(out)), "by_kind": out["kind"].value_counts().to_dict()}


def later_payment_pairs(logs: pd.DataFrame) -> set[tuple[str, str]]:
    """Pairs with a non-zero V -> r transfer after their first zero-value V -> r transfer."""
    z = logs[logs["kind"] == "poison_zero"].groupby(["sender", "receiver"])["ts"].min()
    p = logs[logs["kind"] == "payout"].groupby(["sender", "receiver"])["ts"].max()
    j = pd.concat([z.rename("z"), p.rename("p")], axis=1, join="inner")
    return set(j.index[j["p"] > j["z"]])


def stage_tx(chain: str) -> dict:
    st.load_env_token()
    from src import fetch_hypersync_tx as ftx
    from hypersync import TransactionField as F
    logs = pd.read_parquet(_dir(chain) / "logs.parquet")
    keep = later_payment_pairs(logs)
    z = logs[(logs["kind"] == "poison_zero")
             & pd.MultiIndex.from_arrays([logs["sender"], logs["receiver"]]).isin(keep)]
    hashes = sorted(set(z["tx_hash"].str.lower()))
    res = ftx.query_transactions_verified(chain, ftx.hash_selections(hashes),
                                          require_fields=["from"],
                                          from_block=int(z["block_number"].min()),
                                          to_block=int(z["block_number"].max()) + 1,
                                          fields=[F.HASH, F.BLOCK_NUMBER, F.FROM])
    pq.write_table(res["table"], _dir(chain) / "txs.parquet")
    s = st.tx_summary(chain, hashes, res["table"], res.get("field_coverage"), res.get("rounds"))
    if s["missing"]:
        raise ValueError(f"{chain}: {s['missing']} transactions missing")
    s["pairs_with_later_payment"] = len(keep)
    return s


_C: dict = {}


def _c_init(victims_file: str, legit: list[str]):
    _C["victims"] = np.load(victims_file)
    _C["vpad"] = pa.array([km.TOPIC_PAD + a.decode() for a in _C["victims"]])
    _C["legit"] = pa.array(sorted(legit))
    pa.set_cpu_count(1)


def _c_chunk(chunk_dir: str) -> pd.DataFrame:
    """Legitimate transfers of the victims in one chunk: (victim, x, first ts)."""
    cd = Path(chunk_dir)
    victims = _C["victims"]
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    bnum = bl["number"].astype("uint64").to_numpy()
    bts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x)) \
        .astype("int64").to_numpy()
    o = np.argsort(bnum)
    bnum, bts = bnum[o], bts[o]
    V, X, T = [], [], []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(
            columns=["address", "data", "topic1", "topic2", "block_number"], batch_size=2_000_000):
        m = pc.or_(pc.is_in(b.column("topic1"), value_set=_C["vpad"]),
                   pc.is_in(b.column("topic2"), value_set=_C["vpad"]))
        m = pc.and_(m, pc.is_in(b.column("address"), value_set=_C["legit"]))
        m = pc.and_(m, pc.not_equal(b.column("data"), km.ZERO_DATA))
        sub = b.filter(pc.fill_null(m, False))
        if not sub.num_rows:
            continue
        s, r = km._addr(sub.column("topic1")), km._addr(sub.column("topic2"))
        blk = sub.column("block_number").to_numpy().astype(np.uint64)
        pos = np.minimum(np.searchsorted(bnum, blk), len(bnum) - 1)
        if (bnum[pos] != blk).any():
            raise ValueError(f"{cd}: log block without a timestamp")
        ts = bts[pos]
        for vic, oth in ((s, r), (r, s)):
            p = np.minimum(np.searchsorted(victims, vic), len(victims) - 1)
            ok = (victims[p] == vic) & ~km.systemic(oth)
            if ok.any():
                V.append(vic[ok]); X.append(oth[ok]); T.append(ts[ok])
    if not V:
        return pd.DataFrame(columns=["victim", "x", "ts"])
    df = pd.DataFrame({"victim": np.concatenate(V), "x": np.concatenate(X),
                       "ts": np.concatenate(T)})
    return df.groupby(["victim", "x"], sort=False)["ts"].min().reset_index()


def stage_contacts(chain: str, workers: int) -> dict:
    pairs = pd.read_parquet(_dir(chain) / "pairs.parquet")
    logs = pd.read_parquet(_dir(chain) / "logs.parquet")
    keep = later_payment_pairs(logs)
    hi = pairs[pairs["level"] >= 2]
    vic = sorted({v for v, r in zip(hi["victim"], hi["lookalike"]) if (v, r) in keep})
    victims = np.array(sorted(a[2:] for a in vic), dtype="S40")
    vf = _dir(chain) / "contacts_victims.npy"
    np.save(vf, victims)
    legit = sorted("0x" + a for a in st.registry.load_token_registry(chain).legit_addresses)
    chunks = [str(c) for c in sorted(corpus_glob(st.CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    parts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_c_init,
                             initargs=(str(vf), legit)) as ex:
        for i, part in enumerate(ex.map(_c_chunk, chunks), 1):
            parts.append(part)
            print(f"  {chain}: contacts chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["victim", "x"], sort=False)["ts"].min().reset_index()
    df["victim"] = ["0x" + bytes(v).decode() for v in df["victim"]]
    df["x"] = [bytes(x).decode() for x in df["x"]]
    df.to_parquet(_dir(chain) / "contacts.parquet", index=False)
    return {"victims": int(len(victims)), "contacts": int(len(df))}


def label_one(zeros, out_ts, back_ts, c_first, other_signer: bool, self_pair: bool) -> str:
    r = rt.label_pair(zeros, out_ts, back_ts, c_first, other_signer)
    if self_pair and r["class"] == "poisoning_success":
        return "self_pair"
    return r["class"]


def stage_label(chain: str) -> dict:
    pairs = pd.read_parquet(_dir(chain) / "pairs.parquet")
    logs = pd.read_parquet(_dir(chain) / "logs.parquet")
    logs["tx_hash"] = logs["tx_hash"].str.lower()
    keep = later_payment_pairs(logs)
    tt = pq.read_table(_dir(chain) / "txs.parquet").to_pandas()
    tx_from = {st.hex_of(h): st.hex_of(f) for h, f in zip(tt["hash"], tt["from"])}
    ct = pd.read_parquet(_dir(chain) / "contacts.parquet")
    by_v = dict(tuple(ct.groupby("victim")))
    zcount = logs[logs["kind"] == "poison_zero"].groupby(["sender", "receiver"]).size()
    groups = pairlogs.by_pair(logs, keep)      # kinds relative to each pair (reverse pairs)
    out = []
    for v, r, lvl, a, b in pairs[["victim", "lookalike", "level", "a", "b"]].itertuples(index=False):
        m = int(zcount.get((v, r), 0))
        row = {"victim": v, "lookalike": r, "level": int(lvl), "a": int(a), "b": int(b),
               "zero_rows": m, "d0": "no_later_payment", "d2": "no_later_payment"}
        if (v, r) in keep:
            g = groups[(v, r)]
            zl = g[g["kind"] == "poison_zero"]
            zeros = []
            for h, t in zip(zl["tx_hash"], zl["ts"]):
                if h not in tx_from:
                    raise KeyError(f"transaction {h} missing")
                zeros.append((int(t), tx_from[h] == v))
            out_ts = [int(t) for t in g.loc[g["kind"] == "payout", "ts"]]
            back_ts = [int(t) for t in g.loc[g["kind"] == "return", "ts"]]
            row["d0"] = label_one([(t, False) for t, _ in zeros], out_ts, back_ts, rt.NEG_INF,
                                  False, False)
            if lvl >= 2:
                cf = first_match_time(v, r, min(int(lvl), 4),
                                      by_v.get(v, pd.DataFrame(columns=["x", "ts"])))
            else:
                cf = rt.NEG_INF
            row["d2"] = label_one(zeros, out_ts, back_ts, cf, True, v == r)
        out.append(row)
    df = pd.DataFrame(out)
    bad = df[(df["level"] < 2) & (df["zero_rows"] == 0)]
    if len(bad):
        raise ValueError(f"{chain}: {len(bad)} sampled pairs without a zero-value row in the logs")
    d0 = df[df["d0"] == "poisoning_success"].groupby("level").size().to_dict()
    for k, want in OLD_D0[chain].items():
        if int(d0.get(k, 0)) != want:
            raise ValueError(f"{chain}: D0 successes at level {k} = {d0.get(k, 0)}, the old "
                             f"outcome detector found {want}")
    df.to_parquet(_dir(chain) / "labels.parquet", index=False)
    return {"d0_successes_by_level": {str(k): int(v) for k, v in sorted(d0.items())},
            "d2_by_level": {str(k): g["d2"].value_counts().to_dict()
                            for k, g in df.groupby("level")}}


# ----------------------------------------------------------------------------- report
def chain_inputs(chain: str) -> dict:
    lab = pd.read_parquet(_dir(chain) / "labels.parquet")
    pj = json.loads((_dir(chain) / "pairs.json").read_text())
    rel = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    s = rel[rel["d2_class"] == "poisoning_success"]
    return {"labels": lab, "frac": {int(k): v for k, v in pj["sampling_fraction"].items()},
            "succ_lookalikes": s["lookalike"].str.lower().to_numpy()}


def recall_block(succ_r: np.ndarray, miss: pd.DataFrame, rng) -> dict:
    caught = np.concatenate([np.ones(len(succ_r), bool), np.zeros(len(miss), bool)])
    cl = np.concatenate([succ_r, miss["lookalike"].str.lower().to_numpy()])
    n = len(caught)
    out = {"caught": int(len(succ_r)), "missed_levels_2_3": int(len(miss)),
           "recall": round(len(succ_r) / n, 6) if n else None,
           "wilson95": wilson(len(succ_r), n),
           "cluster_boot95_by_address": cluster_boot(caught, cl, rng) if n else None,
           "misses_by_level": {str(k): int(v) for k, v in miss["level"].value_counts()
                               .sort_index().items()},
           "misses_by_ab": [{"a": int(a), "b": int(b), "n": int(c)} for (a, b), c in
                            miss.groupby(["a", "b"]).size().sort_values(ascending=False).items()],
           "rules": {}}
    for name, f in RULES.items():
        k = len(succ_r) + int(f(miss["a"].to_numpy(), miss["b"].to_numpy()).sum())
        out["rules"][name] = {"recall": round(k / n, 6) if n else None, "wilson95": wilson(k, n)}
    return out


def low_block(lab: pd.DataFrame, frac: dict, rng) -> dict:
    lo = lab[lab["level"] < 2]
    pos = (lo["d2"] == "poisoning_success").to_numpy()
    f = lo["level"].map(frac).to_numpy(dtype=float)
    est = ht_estimate(lo["zero_rows"].to_numpy(dtype=float), f, pos, rng)
    est["d0_positive_in_sample"] = int((lo["d0"] == "poisoning_success").sum())
    return est


def report(chains=CHAINS) -> dict:
    rng = np.random.default_rng(SEED)
    wp4 = json.loads((STACK_RESULTS / "wp4_null.json").read_text())
    res = {"design": "docs/WP3_DESIGN.md", "window_days": WINDOW_S // 86_400, "seed": SEED,
           "bootstrap": BOOT, "chains": {}}
    all_s, all_m, all_lo = [], [], []
    for c in chains:
        x = chain_inputs(c)
        lab = x["labels"]
        miss = lab[(lab["level"] >= 2) & (lab["d2"] == "poisoning_success")]
        cr = recall_block(x["succ_lookalikes"], miss, rng)
        cr["outcome_positive_levels_0_1"] = low_block(lab, x["frac"], rng)
        cells = wp4["chains"][c]["grid"]["pairs"]["cells"]
        cr["pairs_flagged_in_frame"] = {
            name: int(sum(z["count"] for z in cells if f(np.array(z["a"]), np.array(z["b"]))))
            for name, f in RULES.items()}
        res["chains"][c] = cr
        all_s.append(x["succ_lookalikes"]); all_m.append(miss)
        all_lo.append(cr["outcome_positive_levels_0_1"])
    pooled = recall_block(np.concatenate(all_s), pd.concat(all_m, ignore_index=True), rng)
    pooled["note"] = "sum over the chains run, not over independent actors"
    est = sum(z["estimate"] for z in all_lo)
    pooled["floor_if_every_level_0_1_pair_were_an_attack"] = round(
        pooled["caught"] / (pooled["caught"] + pooled["missed_levels_2_3"] + est), 6)
    res["pooled"] = pooled
    for c in chains:
        cr = res["chains"][c]
        cr["floor_if_every_level_0_1_pair_were_an_attack"] = round(
            cr["caught"] / (cr["caught"] + cr["missed_levels_2_3"]
                            + cr["outcome_positive_levels_0_1"]["estimate"]), 6)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["pairs", "logs", "tx", "contacts", "label", "all",
                                      "report"])
    ap.add_argument("chains", nargs="*", default=list(CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "report":
        out = report(tuple(a.chains))
        (STACK_RESULTS / "wp3_recall.json").write_text(json.dumps(out, indent=1) + "\n")
        print("wrote results/wp3_recall.json")
        return 0
    stages = ["pairs", "logs", "tx", "contacts", "label"] if a.stage == "all" else [a.stage]
    for c in a.chains:
        for s in stages:
            fn = {"pairs": lambda: stage_pairs(c), "logs": lambda: stage_logs(c, a.workers),
                  "tx": lambda: stage_tx(c), "contacts": lambda: stage_contacts(c, a.workers),
                  "label": lambda: stage_label(c)}[s]
            r = fn()
            (_dir(c) / f"{s}_summary.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
            print(f"{c} {s}: {json.dumps(r, default=str)[:400]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
