"""WP4: a union-bound chance model for address matches (docs/WP4_DESIGN.md).

Purpose
-------
Under H0 a candidate address r is uniform and independent of the victim's counterparty set C
(size n). For any fixed C, P(some c in C matches r with prefix >= i and suffix >= j) <=
n * 16^-(i+j). Summing n over the candidate rows gives S, and S * 16^-(i+j) bounds the expected
number of chance rows (and chance pairs and chance addresses) in that region. This script
computes S, the observed counts per level in rows, pairs (V, r) and addresses r, the (a, b) grid,
the checks of H0 on the 1% sample of levels 0-1, and the labels fixed by the design.

Inputs: results/<chain>_features.csv and results/<chain>_detection.json of the detection run (main
checkout); ZKsync and Polygon zkEVM from their detection histograms only (n <= 256 for every row).
Output: results/wp4_null.json, aggregates only.

Stages: `all` (default) scans the feature files and writes the result in one run; `scan` writes, per
chain, the aggregates of the pass (`<chain>_scan.json`) and the deduplicated sample of levels 0-1
(`<chain>_low_sample.parquet`) to --scan-dir; `report` writes the result from those files without
reading a feature file. Both routes give the same bytes (the release package uses the second).

Failure modes: raises if a chain's feature rows at L >= 2 differ from its histogram at any level,
if a level 0 or 1 has no sampled row, or on a missing input. Complexity: one streaming pass over
each feature file (Base about 12 GB); memory dominated by the distinct (V, r) pairs at L >= 2.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ROOT_RESULTS, WORK  # noqa: E402

RESULTS = HERE.parent / "results"
SCAN_DIR = WORK / "wp4"
FEATURE_CHAINS = ("arbitrum-one", "optimism", "base")
HIST_ONLY_CHAINS = ("zksync-era", "polygon-zkevm")
CAP = 256
MAX_LEVEL = 8
BEYOND = 0.01            # design: beyond chance if B_k <= 1% of the observed count at exactly k
FIT_TOL = 0.10           # design: H0 fits levels 0-1 if pooled observed share within 10%
N_BINS = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 256))
COLS = ["victim", "lookalike", "best_level", "sim_prefix", "sim_suffix", "victim_cp_count"]


# ----------------------------------------------------------------------------- model
def bound(s: float, i: int, j: int) -> float:
    """Upper bound on expected chance rows with prefix >= i and suffix >= j, given S = sum n."""
    return s * 16.0 ** -(i + j)


def label(observed_exact: int, observed_atleast: int, b: float) -> str:
    """Design rule for one level in one unit."""
    if b <= BEYOND * observed_exact:
        return "beyond chance"
    if observed_atleast <= b:
        return "consistent with chance"
    return "partly beyond chance"


def share_level1(n: np.ndarray) -> np.ndarray:
    """P(L = 1 | L <= 1, n) when r and the keys of C behave like random addresses."""
    n = np.asarray(n, dtype=float)
    p0 = (1 - 16.0 ** -2) ** n
    p_ge2 = 1 - (1 - 16.0 ** -4) ** n
    p1 = 1 - p0 - p_ge2
    return p1 / (p0 + p1)


def chi2_uniform(counts: list[int]) -> dict:
    """Chi-square of 16 hex-character counts against the uniform distribution (15 df)."""
    from scipy.stats import chi2
    c = np.asarray(counts, dtype=float)
    e = c.sum() / 16
    stat = float(((c - e) ** 2 / e).sum())
    return {"n": int(c.sum()), "chi2": round(stat, 3), "df": 15,
            "p": float(chi2.sf(stat, 15)), "max_rel_dev": round(float(np.abs(c / e - 1).max()), 4)}


# ----------------------------------------------------------------------------- scan
def scan(path: Path, hist: dict[int, int]) -> dict:
    """One pass over a feature file.

    Returns row counts per level, S (weighted sum of n), pair and address levels, the (a, b) grid
    of rows and pairs at L >= 2, the min(a, b) = L agreement, and the deduplicated L <= 1 sample.
    """
    opts = pacsv.ConvertOptions(include_columns=COLS, column_types={
        "victim": pa.string(), "lookalike": pa.string(), "best_level": pa.int8(),
        "sim_prefix": pa.int8(), "sim_suffix": pa.int8(), "victim_cp_count": pa.int32()})
    rd = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=256 << 20),
                        convert_options=opts)
    lv_rows = Counter()
    n_sum_by_level = Counter()
    grid_rows = Counter()
    agree = 0
    hi_parts, lo_parts = [], []
    for b in rd:
        lvl = b.column("best_level").to_numpy()
        n = b.column("victim_cp_count").to_numpy().astype(np.int64)
        lv_rows.update(Counter(lvl.tolist()))
        for k in np.unique(lvl):
            n_sum_by_level[int(k)] += int(n[lvl == k].sum())
        hi = lvl >= 2
        a = b.column("sim_prefix").to_numpy()[hi].clip(0, MAX_LEVEL)
        s = b.column("sim_suffix").to_numpy()[hi].clip(0, MAX_LEVEL)
        grid_rows.update(Counter(zip(a.tolist(), s.tolist())))
        agree += int((np.minimum(a, s) == lvl[hi]).sum())
        t = pa.Table.from_batches([b])
        hi_parts.append(t.filter(pc.greater_equal(t["best_level"], 2)).group_by(
            ["victim", "lookalike"]).aggregate([("best_level", "max"), ("sim_prefix", "max"),
                                                ("sim_suffix", "max")]))
        lo_parts.append(t.filter(pc.less(t["best_level"], 2)).select(
            ["victim", "lookalike", "best_level", "victim_cp_count"]))
    for k in range(2, MAX_LEVEL + 1):
        if lv_rows.get(k, 0) != hist.get(k, 0):
            raise ValueError(f"{path.name}: {lv_rows.get(k, 0)} rows at level {k}, "
                             f"histogram {hist.get(k, 0)}")
    for k in (0, 1):
        if not lv_rows.get(k):
            raise ValueError(f"{path.name}: no sampled row at level {k}")
    w = {k: (hist.get(k, 0) / lv_rows[k] if k < 2 else 1.0) for k in lv_rows}
    s_total = sum(n_sum_by_level[k] * w[k] for k in n_sum_by_level)
    pairs = pa.concat_tables(hi_parts).group_by(["victim", "lookalike"]).aggregate(
        [("best_level_max", "max"), ("sim_prefix_max", "max"), ("sim_suffix_max", "max")])
    pl = pairs["best_level_max_max"].to_numpy()
    grid_pairs = Counter(zip(pairs["sim_prefix_max_max"].to_numpy().clip(0, MAX_LEVEL).tolist(),
                             pairs["sim_suffix_max_max"].to_numpy().clip(0, MAX_LEVEL).tolist()))
    addr = pa.table({"lookalike": pairs["lookalike"], "lvl": pl}).group_by("lookalike").aggregate(
        [("lvl", "max")])
    lo = pa.concat_tables(lo_parts).group_by(["victim", "lookalike"]).aggregate(
        [("best_level", "max"), ("victim_cp_count", "max")])
    return {"rows": dict(lv_rows), "weights": w, "S": s_total,
            "pairs": Counter(pl.tolist()), "addresses": Counter(addr["lvl_max"].to_numpy().tolist()),
            "grid_rows": grid_rows, "grid_pairs": grid_pairs,
            "min_ab_equals_level_rows": agree, "rows_ge2": int(sum(v for k, v in lv_rows.items()
                                                                if k >= 2)),
            "low_sample": lo}


# ----------------------------------------------------------------------------- scan files
def save_scan(sc: dict, hist: dict[int, int], d: Path, chain: str) -> None:
    """Write the aggregates of `scan` (JSON) and its low-level sample (Parquet)."""
    import pyarrow.parquet as pq
    d.mkdir(parents=True, exist_ok=True)
    doc = {"histogram": {str(k): v for k, v in hist.items()},
           "rows": {str(k): v for k, v in sc["rows"].items()},
           "weights": {str(k): v for k, v in sc["weights"].items()}, "S": sc["S"],
           "pairs": {str(k): v for k, v in sc["pairs"].items()},
           "addresses": {str(k): v for k, v in sc["addresses"].items()},
           "grid_rows": [[a, b, c] for (a, b), c in sc["grid_rows"].items()],
           "grid_pairs": [[a, b, c] for (a, b), c in sc["grid_pairs"].items()],
           "min_ab_equals_level_rows": sc["min_ab_equals_level_rows"], "rows_ge2": sc["rows_ge2"]}
    (d / f"{chain}_scan.json").write_text(json.dumps(doc, indent=1) + "\n")
    pq.write_table(sc["low_sample"], d / f"{chain}_low_sample.parquet")


def load_scan(d: Path, chain: str) -> tuple[dict, dict[int, int]]:
    """Inverse of save_scan: the dict `scan` returns, and the histogram it was checked against."""
    import pyarrow.parquet as pq
    doc = json.loads((d / f"{chain}_scan.json").read_text())
    ints = lambda m: Counter({int(k): int(v) for k, v in m.items()})     # noqa: E731
    sc = {"rows": dict(ints(doc["rows"])), "weights": {int(k): v for k, v in doc["weights"].items()},
          "S": doc["S"], "pairs": ints(doc["pairs"]), "addresses": ints(doc["addresses"]),
          "grid_rows": Counter({(a, b): c for a, b, c in doc["grid_rows"]}),
          "grid_pairs": Counter({(a, b): c for a, b, c in doc["grid_pairs"]}),
          "min_ab_equals_level_rows": doc["min_ab_equals_level_rows"], "rows_ge2": doc["rows_ge2"],
          "low_sample": pq.read_table(d / f"{chain}_low_sample.parquet")}
    return sc, {int(k): int(v) for k, v in doc["histogram"].items()}


# ----------------------------------------------------------------------------- report
def levels_report(counts: Counter, s: float, complete_from: int = 2) -> list[dict]:
    out = []
    for k in range(complete_from, MAX_LEVEL + 1):
        ex = int(counts.get(k, 0))
        ge = int(sum(v for kk, v in counts.items() if kk >= k))
        b = bound(s, k, k)
        out.append({"level": k, "observed_exact": ex, "observed_at_least": ge,
                    "chance_bound_at_least": b, "label": label(ex, ge, b),
                    "not_chance_lower_bound": max(0.0, ex - b)})
    return out


def grid_report(grid: Counter, s: float) -> dict:
    cells = [{"a": a, "b": b, "count": int(c), "asymmetric": a != b}
             for (a, b), c in sorted(grid.items())]
    regions = []
    for i in range(2, MAX_LEVEL + 1):
        for j in range(2, MAX_LEVEL + 1):
            obs = int(sum(c for (a, b), c in grid.items() if a >= i and b >= j))
            if obs:
                regions.append({"prefix_at_least": i, "suffix_at_least": j,
                                "observed_lower_bound": obs, "chance_bound": bound(s, i, j)})
    return {"cells": cells, "regions": regions}


def checks_low(lo: pa.Table) -> dict:
    lvl = lo["best_level_max"].to_numpy()
    n = lo["victim_cp_count_max"].to_numpy()
    addrs = np.unique(lo["lookalike"].to_numpy(zero_copy_only=False))
    first = Counter(a[2] for a in addrs)
    last = Counter(a[-1] for a in addrs)
    hexd = "0123456789abcdef"
    lead = np.array([len(a[2:]) - len(a[2:].lstrip("0")) for a in addrs])
    out = {"pairs": int(len(lvl)), "addresses": int(len(addrs)),
           "first_char": chi2_uniform([first.get(c, 0) for c in hexd]),
           "last_char": chi2_uniform([last.get(c, 0) for c in hexd]),
           "leading_zeros_1_to_5_share": round(float(((lead >= 1) & (lead <= 5)).mean()), 6),
           "leading_zeros_expected_share": round(1 / 16 - 16.0 ** -6, 6), "bins": []}
    exp_all = share_level1(n)
    for lo_n, hi_n in N_BINS:
        m = (n >= lo_n) & (n <= hi_n)
        k, tot = int((lvl[m] == 1).sum()), int(m.sum())
        out["bins"].append({"n_from": lo_n, "n_to": hi_n, "pairs": tot, "level1": k,
                            "observed_share": round(k / tot, 6) if tot else None,
                            "expected_share": round(float(exp_all[m].mean()), 6) if tot else None})
    obs = float((lvl == 1).mean())
    exp = float(exp_all.mean())
    out["pooled"] = {"observed_share": round(obs, 6), "expected_share": round(exp, 6),
                     "ratio": round(obs / exp, 4),
                     "fits_levels_0_1": abs(obs / exp - 1) <= FIT_TOL}
    return out


def detection_hist(chain: str) -> dict[int, int]:
    return {int(k): int(v) for k, v in json.loads(
        (ROOT_RESULTS / f"{chain}_detection.json").read_text())["best_match_level_histogram"].items()}


def chain_report(chain: str, scan_dir: Path | None = None) -> dict:
    if scan_dir is None:
        hist = detection_hist(chain)
        sc = scan(ROOT_RESULTS / f"{chain}_features.csv", hist)
    else:
        sc, hist = load_scan(scan_dir, chain)
    s = sc["S"]
    return {"histogram": hist, "S_sum_n": round(s, 1), "rows_total": sum(hist.values()),
            "sampling_weights_levels_0_1": {str(k): round(v, 4) for k, v in sc["weights"].items()
                                            if k < 2},
            "levels": {"rows": levels_report(Counter(hist), s),
                       "pairs": levels_report(sc["pairs"], s),
                       "addresses": levels_report(sc["addresses"], s)},
            "grid": {"rows": grid_report(sc["grid_rows"], s),
                     "pairs": grid_report(sc["grid_pairs"], s),
                     "min_ab_equals_level_share_rows": round(
                         sc["min_ab_equals_level_rows"] / sc["rows_ge2"], 6)},
            "h0_checks_levels_0_1": checks_low(sc["low_sample"])}


def hist_only_report(chain: str) -> dict:
    hist = {int(k): int(v) for k, v in json.loads(
        (ROOT_RESULTS / f"{chain}_detection.json").read_text())["best_match_level_histogram"].items()}
    rows = sum(hist.values())
    s = float(CAP * rows)
    return {"histogram": hist, "rows_total": rows, "S_bound": s,
            "note": "no feature file: n <= 256 assumed for every row",
            "levels": {"rows": levels_report(Counter(hist), s)}}


def run(scan_dir: Path | None = None) -> dict:
    res = {"design": "docs/WP4_DESIGN.md", "beyond_chance_rule": BEYOND,
           "fit_tolerance": FIT_TOL, "chains": {}}
    for c in FEATURE_CHAINS:
        res["chains"][c] = chain_report(c, scan_dir)
        print(f"  {c} done", file=sys.stderr, flush=True)
    for c in HIST_ONLY_CHAINS:
        res["chains"][c] = hist_only_report(c)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", nargs="?", choices=["all", "scan", "report"], default="all")
    ap.add_argument("--out", default=str(RESULTS / "wp4_null.json"))
    ap.add_argument("--scan-dir", default=str(SCAN_DIR))
    a = ap.parse_args(argv)
    if a.stage == "scan":
        for c in FEATURE_CHAINS:
            hist = detection_hist(c)
            save_scan(scan(ROOT_RESULTS / f"{c}_features.csv", hist), hist, Path(a.scan_dir), c)
            print(f"  {c} scanned", file=sys.stderr, flush=True)
        return 0
    res = run(Path(a.scan_dir) if a.stage == "report" else None)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
