"""WP5: attack and success rates per unit of exposure (docs/WP5_DESIGN.md).

Purpose
-------
Exposure per chain and UTC month from the registry stablecoins: T (non-zero Transfer logs),
U (volume at $1), S (distinct senders, exact). Attack pairs and successes (D2) per unit of
exposure, and ZKsync's expected successes at the pooled conversion of the optimistic chains.

Stages
  scan <chain>   corpus scan -> WORK/wp5/<chain>/chunk_<i>.parquet (month, sender) and
                 scan_summary.json (T and U per month)
  merge <chain>  distinct senders per month and over the whole history -> exposure.json
  report         results/wp5_exposure.json

Failure modes: raises on a missing input, a stablecoin without decimals, a log block without a
timestamp, a chain without completed chunks. Complexity: one pass over each corpus; memory per
merge bounded by the distinct senders of one month (whole history: of the chain).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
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
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
import keymatch as km  # noqa: E402
import success_transactions as st  # noqa: E402
import wp2c_dossier as D  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK.parent / "wp5"
ALL_CHAINS = ("arbitrum-one", "optimism", "base", "zksync-era", "polygon-zkevm")
LABEL_CHAINS = ("arbitrum-one", "optimism", "base")
WORKERS_CAP = {"zksync-era": 4}            # machine rule: at most 4 workers on ZKsync
Z95 = 1.959963984540054
SUCCESS, ATTEMPT = 2, 3                     # wp2b_label.CLASSES


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- pure helpers
def month_of(ts: np.ndarray) -> np.ndarray:
    """UTC 'YYYY-MM' of unix seconds."""
    return np.datetime_as_string(np.asarray(ts, dtype="int64").astype("datetime64[s]"),
                                 unit="M")


def garwood(k: int) -> list[float]:
    """Exact Poisson 95% interval for a count k."""
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return [float(lo), float(chi2.ppf(0.975, 2 * k + 2) / 2)]


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p, d = k / n, 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def per(count: int, exposure: float, unit: float) -> dict:
    """Rate per `unit` of exposure with the Garwood interval of the count."""
    if exposure <= 0:
        return {"rate": None, "ci95": None}
    lo, hi = garwood(count)
    f = unit / exposure
    return {"rate": count * f, "ci95": [lo * f, hi * f]}


def expected_zero(n_attacks: int, k: int, n: int) -> dict:
    """Expected successes among n_attacks at the pooled conversion k / n, with the Wilson
    interval of the conversion carried through, and P(0 successes) at the point rate."""
    p = k / n
    lo, hi = wilson(k, n)
    return {"attack_pairs_bound": n_attacks, "pooled_conversion": p,
            "expected": n_attacks * p, "expected_ci95": [n_attacks * lo, n_attacks * hi],
            "p_zero_at_point_rate": (1 - p) ** n_attacks}


# ----------------------------------------------------------------------------- scan
_S: dict = {}


def _init(stable: dict[str, int]):
    _S["stable"] = stable
    _S["toks"] = pa.array(sorted(stable))
    pa.set_cpu_count(1)


def scan_chunk(args) -> dict:
    """One chunk: T and U per month, and the (month, sender) pairs written to out_file."""
    chunk_dir, out_file = args
    cd = Path(chunk_dir)
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    bnum = bl["number"].astype("uint64").to_numpy()
    bts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x)) \
        .astype("int64").to_numpy()
    o = np.argsort(bnum)
    bnum, bts = bnum[o], bts[o]
    T: dict[str, int] = {}
    U: dict[str, float] = {}
    parts = []
    for b in pq.ParquetFile(cd / "logs.parquet").iter_batches(
            columns=["address", "data", "topic1", "block_number"], batch_size=2_000_000):
        addr = pc.utf8_lower(b.column("address"))
        data = pc.utf8_lower(b.column("data"))
        m = pc.and_(pc.is_in(addr, value_set=_S["toks"]),
                    pc.and_(pc.equal(pc.utf8_length(data), 66), pc.not_equal(data, km.ZERO_DATA)))
        sub = b.filter(pc.fill_null(m, False))
        if not sub.num_rows:
            continue
        blk = sub.column("block_number").to_numpy().astype(np.uint64)
        pos = np.minimum(np.searchsorted(bnum, blk), len(bnum) - 1)
        if (bnum[pos] != blk).any():
            raise ValueError(f"{cd}: log block without a timestamp")
        mon = month_of(bts[pos])
        tok = np.asarray(pc.utf8_lower(sub.column("address")).to_numpy(zero_copy_only=False))
        dd = np.asarray(pc.utf8_lower(sub.column("data")).to_numpy(zero_copy_only=False))
        usd = np.array([int(x, 16) / 10 ** _S["stable"][t] for x, t in zip(dd, tok)], dtype=float)
        for mo, cnt in zip(*np.unique(mon, return_counts=True)):
            T[str(mo)] = T.get(str(mo), 0) + int(cnt)
        df = pd.DataFrame({"m": mon, "u": usd})
        for mo, s in df.groupby("m")["u"].sum().items():
            U[str(mo)] = U.get(str(mo), 0.0) + float(s)
        snd = km._addr(sub.column("topic1"))
        parts.append(pd.DataFrame({"month": mon, "sender": snd}).drop_duplicates())
    if parts:
        pd.concat(parts, ignore_index=True).drop_duplicates().to_parquet(out_file, index=False)
    else:
        pd.DataFrame({"month": pd.Series(dtype=str), "sender": pd.Series(dtype=object)}) \
            .to_parquet(out_file, index=False)
    return {"T": T, "U": U}


# Decimals missing from analysis/config/token_decimals.json, read from the chain on 2 Dec 2026
# (eth_call decimals() against the public endpoints of analysis/src/token_meta.py: zkevm-rpc.com,
# 1rpc.io/polygon/zkevm, polygon-zkevm.drpc.org; each value answered identically by at least two
# of them, the others erred). Used only where the shared file has no entry; the shared file is
# not changed (Paper 4 ships it).
DECIMALS_FETCHED = {("polygon-zkevm", "0x1e4a5963abfd975d8c9021ce480b42188849d41d"): 6,   # USDT
                    ("polygon-zkevm", "0xa8ce8aee21bc2a48a5ef670afcc9274c7bbbc035"): 6,   # USDC
                    ("polygon-zkevm", "0xc5015b9d9161dca7e18e32f6f25c4ad850731fd4"): 18,  # DAI
                    ("polygon-zkevm", "0x4f9a0e7fd2bf6067db6994cf12e4495df938e6e9"): 18}  # WETH


def stable_tokens(chain: str) -> dict[str, int]:
    """Registry stablecoins of a chain with their decimals; raises on a missing value."""
    reg = json.loads((D.ANALYSIS / "config" / "tokens.json").read_text())["chains"][chain]
    dec = json.loads((D.ANALYSIS / "config" / "token_decimals.json").read_text()).get(chain, {})
    known = {}
    for k, v in dec.items():
        d = v.get("decimals") if isinstance(v, dict) else v
        if d is not None:
            known[k.lower()] = int(d)
    out = {}
    for k, v in reg.items():
        if str(v.get("symbol", "")).upper() in D.STABLE_SYMBOLS:
            t = k.lower()
            d = known.get(t, DECIMALS_FETCHED.get((chain, t)))
            if d is None:
                raise ValueError(f"no decimals for stablecoin {t} on {chain}")
            out[t] = d
    if not out:
        raise ValueError(f"{chain}: no registry stablecoin")
    return out


def stage_scan(chain: str, workers: int) -> dict:
    chunks = [str(c) for c in sorted(corpus_glob(st.CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain}")
    stable = stable_tokens(chain)
    T: dict[str, int] = {}
    U: dict[str, float] = {}
    w = min(workers, WORKERS_CAP.get(chain, workers))
    args = [(c, str(_dir(chain) / f"chunk_{i:04d}.parquet")) for i, c in enumerate(chunks)]
    with ProcessPoolExecutor(max_workers=w, initializer=_init, initargs=(stable,)) as ex:
        for i, r in enumerate(ex.map(scan_chunk, args), 1):
            for k, v in r["T"].items():
                T[k] = T.get(k, 0) + v
            for k, v in r["U"].items():
                U[k] = U.get(k, 0.0) + v
            print(f"  {chain}: exposure chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    s = {"stablecoins": sorted(stable), "T": dict(sorted(T.items())),
         "U": {k: round(v, 2) for k, v in sorted(U.items())}}
    (_dir(chain) / "scan_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    return {"months": len(T), "T": sum(T.values()), "U": round(sum(U.values()), 2)}


def stage_merge(chain: str) -> dict:
    files = sorted(_dir(chain).glob("chunk_*.parquet"))
    if not files:
        raise FileNotFoundError(f"{chain}: no chunk files; run scan first")
    months = sorted({m for f in files for m in
                     pq.read_table(f, columns=["month"]).column("month").unique().to_pylist()})
    S, whole = {}, None
    for mo in months:
        arrs = [pq.read_table(f, filters=[("month", "=", mo)], columns=["sender"])
                .column("sender").to_numpy(zero_copy_only=False) for f in files]
        u = np.unique(np.concatenate([np.asarray(a).astype("S40") for a in arrs]))
        S[mo] = int(len(u))
        whole = u if whole is None else np.union1d(whole, u)
    out = {"S": S, "S_whole": int(len(whole)) if whole is not None else 0}
    (_dir(chain) / "senders.json").write_text(json.dumps(out, indent=1) + "\n")
    return {"months": len(S), "S_whole": out["S_whole"]}


# ----------------------------------------------------------------------------- report
def attacks(chain: str) -> pd.DataFrame:
    t = pq.read_table(WP2A_WORK / chain / "wp2b_pairs.parquet",
                      columns=["d2_code", "d2_poison_ts"]).to_pandas()
    t = t[t["d2_code"].isin([SUCCESS, ATTEMPT])]
    return pd.DataFrame({"month": month_of(t["d2_poison_ts"].to_numpy()),
                         "success": (t["d2_code"] == SUCCESS).to_numpy()})


def end_month(chain: str) -> str:
    import wp2d_window as wd
    return str(month_of(np.array([wd.corpus_end(chain)]))[0])


def report() -> dict:
    res = {"design": "docs/WP5_DESIGN.md", "label": "D2", "chains": {}, "monthly": {}}
    pooled_k = pooled_n = 0
    for c in ALL_CHAINS:
        sc = json.loads((_dir(c) / "scan_summary.json").read_text())
        se = json.loads((_dir(c) / "senders.json").read_text())
        T, U = sum(sc["T"].values()), sum(sc["U"].values())
        e = {"T": T, "U_usd": round(U, 2), "S": se["S_whole"], "end_month_partial": end_month(c)}
        if c in LABEL_CHAINS:
            a = attacks(c)
            n, k = int(len(a)), int(a["success"].sum())
            pooled_k += k
            pooled_n += n
            e.update({"attack_pairs": n, "successes": k,
                      "successes_per_100k_attacks": {"rate": 1e5 * k / n,
                                                     "ci95": [1e5 * x for x in wilson(k, n)]}})
            by_m = a.groupby("month")["success"].agg(["size", "sum"])
        else:
            by_m = pd.DataFrame(columns=["size", "sum"])
            e["successes"] = 0
            e["attack_pairs"] = None
        for name, cnt in (("attack_pairs", e["attack_pairs"]), ("successes", e["successes"])):
            if cnt is None:
                continue
            e[f"{name}_per_1M_transfers"] = per(cnt, T, 1e6)
            e[f"{name}_per_1M_usd"] = per(cnt, U, 1e6)
            e[f"{name}_per_1k_senders"] = per(cnt, se["S_whole"], 1e3)
        res["chains"][c] = e
        res["monthly"][c] = [{"month": m, "T": sc["T"].get(m, 0), "U_usd": sc["U"].get(m, 0.0),
                              "S": se["S"].get(m, 0),
                              "attack_pairs": int(by_m["size"].get(m, 0)) if len(by_m) else 0,
                              "successes": int(by_m["sum"].get(m, 0)) if len(by_m) else 0}
                             for m in sorted(set(sc["T"]) | set(by_m.index))]
    zk = pd.read_csv(ROOT_RESULTS / "zksync-era_labelled_direct.csv", usecols=["class"])
    bound = int(zk["class"].isin(["poisoning_attempt", "poisoning_success"]).sum())
    res["zksync_expected_successes"] = {
        **expected_zero(bound, pooled_k, pooled_n), "observed": 0,
        "note": "attack pairs bounded by the D0 pairs; no pair has a later payment"}
    res["polygon_zkevm"] = "no attempts observed (no candidate at level 4 or more)"
    res["pooled_optimistic"] = {"attack_pairs": pooled_n, "successes": pooled_k,
                                "note": "sum over the three chains, not over independent actors"}
    res["amendment_1"] = ("rates per $1M of U are kept as designed but not reported: U is dominated "
                          "by round trips and transfers of $1M or more in proportions that vary by "
                          "orders of magnitude (results/wp5_volume_check.json)")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["scan", "merge", "all", "report"])
    ap.add_argument("chains", nargs="*", default=list(ALL_CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "report":
        (STACK_RESULTS / "wp5_exposure.json").write_text(json.dumps(report(), indent=1) + "\n")
        print("wrote results/wp5_exposure.json")
        return 0
    for c in a.chains:
        for s in (["scan", "merge"] if a.stage == "all" else [a.stage]):
            r = stage_scan(c, a.workers) if s == "scan" else stage_merge(c)
            print(f"{c} {s}: {json.dumps(r)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
