"""WP3, third step: dust lures, a class the 4/4 rule cannot see (docs/WP3_DUST_DESIGN.md).

Purpose
-------
Counts sub-dollar stablecoin and WETH transfers from L to the victims of the zero-value attack
pairs (WP2a) where L has the displayed form (first and last four hex characters) of an earlier
counterparty X != L of V, and labels those pairs with the label's rules (known counterparty,
success within 30 days, attempt).

Stages (each writes WORK/wp3_dust/<chain>/<stage>.*; `all` runs them in order)
  dust      corpus scan -> dust_pairs.parquet (v, l, first, last, n)
  contacts  keymatch.scan on targets (v, key32(l)) -> lure_candidates.parquet (t_other < last)
  pairlogs  registry logs between v and l of the candidates (step-4 scanner) -> pairlogs.parquet
  label     -> labels.parquet
  report    results/wp3_dust.json (pooled over the chains run)

Failure modes: raises on a missing input, a WETH day absent from the price snapshot, an unsorted
WP2a dictionary, a log block without a timestamp. Complexity: one pass over the corpus per scan
stage; memory dominated by the distinct (v, l) dust pairs of a chain.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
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
import pairlogs  # noqa: E402
import success_transactions as st  # noqa: E402
import wp2c_dossier as D  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK.parent / "wp3_dust"
CHAINS = ("arbitrum-one", "optimism", "base")
WINDOW_S = 30 * 86_400
DUST_USD = 1.0
WETH_MIN_PRICE = 500.0         # loose pre-filter bound; every candidate is then priced exactly
CODE = {0: "no_qualifying_row", 1: "known_counterparty", 2: "poisoning_success",
        3: "poisoning_attempt"}                                   # wp2b_label.CLASSES


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- pure helpers
def hex_threshold(raw: int) -> str:
    """The ERC-20 data string of a raw amount (lower-case, 64 hex digits): comparing a data
    string with it as text is comparing the amounts."""
    return "0x" + format(raw, "064x")


def day_of(ts: int) -> str:
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).date().isoformat()


def weth_below(raw: np.ndarray, ts: np.ndarray, close, dec: int) -> np.ndarray:
    """Exact test of WETH amounts against $1 at the day's close; raises on a missing day."""
    out = np.zeros(len(raw), dtype=bool)
    for i, (r, t) in enumerate(zip(raw, ts)):
        try:
            out[i] = int(r) / 10 ** dec * close(day_of(int(t))) < DUST_USD
        except KeyError as e:
            raise ValueError(f"no ETH price for the day of ts {t}") from e
    return out


def label_pair(rows: pd.DataFrame, t_other: float, usd_of) -> dict:
    """Class of one dust pair. rows: logs between V and L with kind (payout V->L non-zero,
    return L->V non-zero, poison_zero V->L zero), ts, token, data. usd_of(token, data, ts) ->
    float or None. Returns class, lure_ts, first_payout_ts, loss_F, zero_rows."""
    ret = rows[rows["kind"] == "return"]
    dust_ts = sorted(int(t) for t, tok, d in zip(ret["ts"], ret["token"], ret["data"])
                     if t > t_other and (u := usd_of(tok, d, t)) is not None and u < DUST_USD)
    zero_rows = int((rows["kind"] == "poison_zero").sum())
    if not dust_ts:
        return {"class": "no_time_respecting_match", "lure_ts": None, "first_payout_ts": None,
                "loss_F": 0.0, "zero_rows": zero_rows}
    tl = dust_ts[0]
    nz = rows[rows["kind"].isin(["payout", "return"])]
    if (nz["ts"] < tl).any():
        return {"class": "known_counterparty", "lure_ts": tl, "first_payout_ts": None,
                "loss_F": 0.0, "zero_rows": zero_rows}
    pay = rows[(rows["kind"] == "payout") & (rows["ts"] > tl) & (rows["ts"] <= tl + WINDOW_S)]
    if len(pay):
        loss = 0.0
        for tok, d, t in zip(pay["token"], pay["data"], pay["ts"]):
            u = usd_of(tok, d, t, stable_only=True)
            loss += u or 0.0
        return {"class": "poisoning_success", "lure_ts": tl,
                "first_payout_ts": int(pay["ts"].min()), "loss_F": loss, "zero_rows": zero_rows}
    return {"class": "poisoning_attempt", "lure_ts": tl, "first_payout_ts": None, "loss_F": 0.0,
            "zero_rows": zero_rows}


def make_usd_of(pricer):
    def usd_of(tok, data, ts, stable_only: bool = False):
        tok = str(tok).lower()
        sym = pricer.symbols.get(tok)
        if stable_only and sym not in D.STABLE_SYMBOLS:
            return 0.0
        try:
            return pricer.usd(tok, int(data, 16), int(ts))
        except KeyError as e:
            raise ValueError(f"no price for the day of ts {ts}") from e
    return usd_of


# ----------------------------------------------------------------------------- dust scan
_W: dict = {}


def _d_init(victims_file: str, stable_by_dec: dict, weth: dict, closes: dict):
    v = np.load(victims_file)
    _W["vpad"] = pa.array([km.TOPIC_PAD + a.decode() for a in v])
    _W["stable"] = {d: pa.array(sorted(t)) for d, t in stable_by_dec.items()}
    _W["weth"] = weth
    _W["closes"] = closes
    pa.set_cpu_count(1)


def _d_chunk(chunk_dir: str) -> pd.DataFrame:
    cd = Path(chunk_dir)
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    bnum = bl["number"].astype("uint64").to_numpy()
    bts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x)) \
        .astype("int64").to_numpy()
    o = np.argsort(bnum)
    bnum, bts = bnum[o], bts[o]
    weth_toks = pa.array(sorted(_W["weth"]))
    all_toks = pa.array(sorted({t for a in _W["stable"].values() for t in a.to_pylist()}
                               | set(_W["weth"])))
    parts = []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(
            columns=["address", "data", "topic1", "topic2", "block_number"], batch_size=2_000_000):
        addr = pc.utf8_lower(b.column("address"))
        m = pc.and_(pc.is_in(addr, value_set=all_toks), pc.is_in(b.column("topic2"),
                                                                  value_set=_W["vpad"]))
        data = pc.utf8_lower(b.column("data"))
        m = pc.and_(m, pc.and_(pc.equal(pc.utf8_length(data), 66),
                               pc.not_equal(data, km.ZERO_DATA)))
        keep = None
        for dec, toks in _W["stable"].items():
            k = pc.and_(pc.is_in(addr, value_set=toks), pc.less(data, hex_threshold(10 ** dec)))
            keep = k if keep is None else pc.or_(keep, k)
        wbound = min(hex_threshold(int(10 ** d / WETH_MIN_PRICE)) for d in _W["weth"].values())
        wk = pc.and_(pc.is_in(addr, value_set=weth_toks), pc.less(data, wbound))
        keep = wk if keep is None else pc.or_(keep, wk)
        sel = pc.fill_null(pc.and_(m, keep), False)
        sub = b.filter(sel)
        if not sub.num_rows:
            continue
        tok = np.asarray(pc.utf8_lower(sub.column("address")).to_numpy(zero_copy_only=False))
        dd = np.asarray(pc.utf8_lower(sub.column("data")).to_numpy(zero_copy_only=False))
        s, r = km._addr(sub.column("topic1")), km._addr(sub.column("topic2"))
        blk = sub.column("block_number").to_numpy().astype(np.uint64)
        pos = np.minimum(np.searchsorted(bnum, blk), len(bnum) - 1)
        if (bnum[pos] != blk).any():
            raise ValueError(f"{cd}: log block without a timestamp")
        ts = bts[pos]
        ok = (s != r) & ~km.systemic(s)
        isw = np.isin(tok, list(_W["weth"]))
        if isw.any():
            wok = np.zeros(len(ok), dtype=bool)
            for wt, wd in _W["weth"].items():
                idx = np.where(isw & ok & (tok == wt))[0]
                if len(idx):
                    raw = np.array([int(x, 16) for x in dd[idx]], dtype=object)
                    wok[idx[weth_below(raw, ts[idx], _W["closes"].__getitem__, wd)]] = True
            ok = ok & (~isw | wok)
        if ok.any():
            parts.append(pd.DataFrame({"v": r[ok], "l": s[ok], "ts": ts[ok]}))
    if not parts:
        return pd.DataFrame(columns=["v", "l", "first", "last", "n"])
    df = pd.concat(parts, ignore_index=True)
    return df.groupby(["v", "l"], sort=False)["ts"].agg(first="min", last="max", n="size") \
        .reset_index()


def _chunks(chain: str) -> list[str]:
    cs = [str(c) for c in sorted(corpus_glob(st.CORPUS, chain))
          if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not cs:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    return cs


def stage_dust(chain: str, workers: int) -> dict:
    d = WP2A_WORK / chain
    dictionary = np.load(d / "addresses.npy", mmap_mode="r")
    victims = np.asarray(dictionary[np.load(d / "victim_ids.npy")])
    vf = _dir(chain) / "frame_victims.npy"
    np.save(vf, np.sort(victims))
    pricer = D.load_pricer(chain)
    stable_by_dec: dict[int, list[str]] = {}
    weth = {}
    for t, s in pricer.symbols.items():
        if s in D.STABLE_SYMBOLS:
            stable_by_dec.setdefault(pricer.decimals[t], []).append(t)
        elif s == "WETH":
            weth[t] = pricer.decimals[t]
    from src import prices
    series, _ = prices.load_snapshot(D.PRICE_DIR)
    closes = dict(series.closes)
    parts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_d_init,
                             initargs=(str(vf), stable_by_dec, weth, closes)) as ex:
        cs = _chunks(chain)
        for i, part in enumerate(ex.map(_d_chunk, cs), 1):
            parts.append(part)
            print(f"  {chain}: dust chunk {i}/{len(cs)}", file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["v", "l"], sort=False).agg(first=("first", "min"), last=("last", "max"),
                                                n=("n", "sum")).reset_index()
    df.to_parquet(_dir(chain) / "dust_pairs.parquet", index=False)
    return {"frame_victims": int(len(victims)), "dust_pairs": int(len(df)),
            "dust_rows": int(df["n"].sum()), "victims_with_dust": int(df["v"].nunique())}


def stage_contacts(chain: str, workers: int) -> dict:
    df = pd.read_parquet(_dir(chain) / "dust_pairs.parquet")
    v = df["v"].to_numpy().astype("S40")
    l_ = df["l"].to_numpy().astype("S40")
    victims = np.unique(v)
    vidx = np.searchsorted(victims, v)
    tk = km.target(vidx, km.key32(l_))
    targets = np.unique(tk)
    legit = sorted("0x" + a for a in st.registry.load_token_registry(chain).legit_addresses)
    m = km.scan(chain, victims, targets, legit, _dir(chain), workers, "dust")
    m = m.set_index("tk")
    j = pd.DataFrame({"tk": tk}).join(m, on="tk")
    t_other = km.first_other_than(l_, j["x1"].to_numpy(), j["t1"].to_numpy(),
                                  j["x2"].to_numpy(), j["t2"].to_numpy())
    df["t_other"] = t_other
    cand = df[df["t_other"] < df["last"]].reset_index(drop=True)
    cand.to_parquet(_dir(chain) / "lure_candidates.parquet", index=False)
    return {"targets": int(len(targets)), "pairs_with_match_before_last_dust": int(len(cand))}


def stage_pairlogs(chain: str, workers: int) -> dict:
    c = pd.read_parquet(_dir(chain) / "lure_candidates.parquet")
    pairs = {("0x" + bytes(a).decode(), "0x" + bytes(b).decode())
             for a, b in zip(c["v"], c["l"])}
    padded = {st.pad(a) for p in pairs for a in p}
    legit = {"0x" + a for a in st.registry.load_token_registry(chain).legit_addresses}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        cs = _chunks(chain)
        for i, part in enumerate(ex.map(st._scan_chunk, [(x, padded, legit, pairs) for x in cs]),
                                 1):
            rows.extend(part)
            print(f"  {chain}: pairlogs chunk {i}/{len(cs)}", file=sys.stderr, flush=True)
    out = pd.DataFrame(rows, columns=["sender", "receiver", "token", "data", "tx_hash",
                                      "log_index", "block_number", "ts", "kind"])
    out.to_parquet(_dir(chain) / "pairlogs.parquet", index=False)
    return {"pairs": len(pairs), "logs": int(len(out))}


def stage_label(chain: str) -> dict:
    c = pd.read_parquet(_dir(chain) / "lure_candidates.parquet")
    logs = pd.read_parquet(_dir(chain) / "pairlogs.parquet")
    wanted = {("0x" + bytes(a).decode(), "0x" + bytes(b).decode()) for a, b in zip(c["v"], c["l"])}
    groups = pairlogs.by_pair(logs, wanted)    # kinds relative to each pair (reverse pairs)
    usd_of = make_usd_of(D.load_pricer(chain))
    d = WP2A_WORK / chain
    dictionary = np.load(d / "addresses.npy", mmap_mode="r")
    if not (np.asarray(dictionary[:-1]) < np.asarray(dictionary[1:])).all():
        raise ValueError(f"{chain}: WP2a dictionary is not sorted")
    wp = pq.read_table(d / "wp2b_pairs.parquet", columns=["v", "l", "d2_code"]).to_pandas()
    wkey = (wp["v"].to_numpy().astype(np.uint64) << np.uint64(32)) | wp["l"].to_numpy().astype(
        np.uint64)
    wmap = pd.Series(wp["d2_code"].to_numpy(), index=wkey)
    out = []
    empty = pd.DataFrame(columns=["kind", "ts", "token", "data"])
    for v, l_, t_other in zip(c["v"], c["l"], c["t_other"]):
        vs, ls = "0x" + bytes(v).decode(), "0x" + bytes(l_).decode()
        r = label_pair(groups.get((vs, ls), empty), float(t_other), usd_of)
        pv = np.searchsorted(dictionary, np.array([v], dtype="S40"))[0]
        pl = np.searchsorted(dictionary, np.array([l_], dtype="S40"))[0]
        wp2b = None
        if (pv < len(dictionary) and dictionary[pv] == bytes(v) and pl < len(dictionary)
                and dictionary[pl] == bytes(l_)):
            k = (np.uint64(pv) << np.uint64(32)) | np.uint64(pl)
            if k in wmap.index:
                wp2b = CODE[int(wmap.loc[k])]
        out.append({"v": vs, "l": ls, **r, "wp2b_d2_class": wp2b})
    df = pd.DataFrame(out)
    df.to_parquet(_dir(chain) / "labels.parquet", index=False)
    return {"classes": df["class"].value_counts().to_dict(),
            "successes_loss_F": round(float(df.loc[df["class"] == "poisoning_success",
                                                   "loss_F"].sum()), 2)}


# ----------------------------------------------------------------------------- report
def chain_block(chain: str) -> dict:
    dust = json.loads((_dir(chain) / "dust_summary.json").read_text())
    con = json.loads((_dir(chain) / "contacts_summary.json").read_text())
    lab = pd.read_parquet(_dir(chain) / "labels.parquet")
    lure = lab[lab["class"] != "no_time_respecting_match"]
    s = lab[lab["class"] == "poisoning_success"]
    delay = (s["first_payout_ts"] - s["lure_ts"]).to_numpy(dtype=float)
    ov = lure[lure["wp2b_d2_class"].notna()]
    return {"frame_victims": dust["frame_victims"], "dust_rows": dust["dust_rows"],
            "dust_pairs": dust["dust_pairs"], "victims_with_dust": dust["victims_with_dust"],
            "pairs_with_match_before_last_dust": con["pairs_with_match_before_last_dust"],
            "lure_pairs": int(len(lure)),
            "classes": {k: int(v) for k, v in lure["class"].value_counts().items()},
            "successes": int(len(s)), "loss_F_usd": round(float(s["loss_F"].sum()), 2),
            "delay_median_s": float(np.median(delay)) if len(delay) else None,
            "delay_within_1h_share": round(float((delay <= 3600).mean()), 6) if len(delay) else None,
            "lure_pairs_with_zero_value_rows": int((lure["zero_rows"] > 0).sum()),
            "overlap_wp2b_d2_class": {k: int(v) for k, v in ov["wp2b_d2_class"].value_counts()
                                      .items()},
            "successes_also_wp2b_pairs": {k: int(v) for k, v in
                                          s["wp2b_d2_class"].fillna("not a WP2b pair")
                                          .value_counts().items()}}


def report(chains=CHAINS) -> dict:
    res = {"design": "docs/WP3_DUST_DESIGN.md", "window_days": 30, "dust_usd": DUST_USD,
           "chains": {c: chain_block(c) for c in chains}}
    keys = ["frame_victims", "dust_rows", "dust_pairs", "lure_pairs", "successes"]
    res["pooled"] = {k: sum(res["chains"][c][k] for c in chains) for k in keys}
    res["pooled"]["loss_F_usd"] = round(sum(res["chains"][c]["loss_F_usd"] for c in chains), 2)
    res["pooled"]["note"] = "sum over the chains run, not over independent actors"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["dust", "contacts", "pairlogs", "label", "all", "report"])
    ap.add_argument("chains", nargs="*", default=list(CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "report":
        (STACK_RESULTS / "wp3_dust.json").write_text(json.dumps(report(tuple(a.chains)),
                                                                indent=1) + "\n")
        print("wrote results/wp3_dust.json")
        return 0
    stages = ["dust", "contacts", "pairlogs", "label"] if a.stage == "all" else [a.stage]
    for c in a.chains:
        for s in stages:
            fn = {"dust": lambda: stage_dust(c, a.workers),
                  "contacts": lambda: stage_contacts(c, a.workers),
                  "pairlogs": lambda: stage_pairlogs(c, a.workers),
                  "label": lambda: stage_label(c)}[s]
            r = fn()
            (_dir(c) / f"{s}_summary.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
            print(f"{c} {s}: {json.dumps(r, default=str)[:400]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
