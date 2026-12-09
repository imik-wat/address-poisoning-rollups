"""WP2d, second step: payout-window sweep and right-censoring (docs/WP2D_DESIGN_WINDOW.md).

Purpose
-------
For the labels D2 and D0, how the successes and their loss change with the payout window
(7, 30, 90, 180 days and to the end of the data), how many attack pairs have a window that the
data do not fully cover (right-censoring), and the delay from poison to first payout.

Inputs: results/relabel_<chain>_labels.csv and _logs.csv (step 4: every pair that has a non-zero
transfer after its first zero-value transfer, with all its payout logs from a whole-corpus scan),
WORK/<chain>/wp2b_pairs.parquet (WP2b: class and poison time of every attack pair), the end of
the data per chain (results/corpus_index.json, recorded from the corpus chunks by
checks/corpus_index.py) and the price snapshot of WP2c Amendment 1 (through wp2d_losses).
Output: results/wp2d_window.json, aggregates only.

Failure modes: raises if W = 30 does not reproduce the label files (counts and floor loss), if
the attempt-or-success pairs differ in number from results/wp2b_<chain>.json, if a step-4 pair of
class attempt or success has no poison time, if a payout falls after the end of the data, or if
the corpus has an unfinished chunk or a gap. Complexity: linear in the attack pairs (about 22.7M
poison times read as one int64 column per chain) and in the step-4 payout logs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2c_dossier as D  # noqa: E402
import wp2d_losses as L  # noqa: E402
from wp2a_candidates import WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

RESULTS = L.RESULTS
INDEX = RESULTS / "corpus_index.json"            # written and checked by checks/corpus_index.py
DAY = 86_400
WINDOWS_D = (7, 30, 90, 180)                      # design, fixed before computing
RECENT_D = 180                                    # rate of the censoring estimate
DELAYS = (("1h", 3_600), ("1d", DAY), ("7d", 7 * DAY), ("30d", 30 * DAY),
          ("90d", 90 * DAY), ("180d", 180 * DAY))
CODE = {"poisoning_success": 2, "poisoning_attempt": 3}   # wp2b_label.CLASSES
OPEN = ("poisoning_success", "poisoning_attempt")
Z95 = 1.959963984540054


def wilson(k: int, n: int) -> list[float] | None:
    """Wilson score 95% interval for k of n (None if n = 0)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + Z95 ** 2 / n
    mid = (p + Z95 ** 2 / (2 * n)) / den
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 8), round(min(1.0, mid + half), 8)]


def _ts_int(ts) -> int:
    if isinstance(ts, str):
        return int(ts, 16) if ts.startswith("0x") else int(ts)
    if hasattr(ts, "timestamp"):
        return int(ts.timestamp())
    return int(ts)


def corpus_end_blocks(chain: str) -> dict:
    """End of the chain's corpus: the last block pulled and the last block with a log, with its time.

    The pull covers [0, end_block]; blocks.parquet lists only blocks that carry a log, so on a chain
    whose final blocks carry none (Polygon zkEVM) the last block with a log is earlier than the end
    block. Raises on an unfinished chunk, a gap between chunk ranges, an empty last chunk, or a
    block beyond the chunk's range.
    """
    cs = sorted(corpus_glob(D.CORPUS, chain), key=lambda c: int(c.name.split("_")[1]))
    if not cs:
        raise FileNotFoundError(f"no corpus chunks for {chain}")
    bad = [c.name for c in cs if not ((c / "_DONE").exists() and (c / "logs.parquet").exists())]
    if bad:
        raise ValueError(f"{chain}: unfinished chunks {bad[:3]}")
    rng = [(int(c.name.split("_")[1]), int(c.name.split("_")[2])) for c in cs]
    if rng[0][0] != 0 or any(a[1] != b[0] for a, b in zip(rng, rng[1:])):
        raise ValueError(f"{chain}: corpus chunk ranges have a gap")
    t = pq.read_table(cs[-1] / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    if t.empty:
        raise ValueError(f"{chain}: the last chunk lists no block")
    end_block, last = rng[-1][1] - 1, int(t["number"].max())
    if last > end_block or int(t["number"].min()) < rng[-1][0]:
        raise ValueError(f"{chain}: a block of the last chunk lies outside its range")
    return {"end_block": end_block, "last_log_block": last,
            "last_log_ts": _ts_int(t.loc[t["number"].idxmax(), "timestamp"])}


def corpus_end(chain: str) -> int:
    """Time of the last block with a log in the chain's corpus (no event of the data is later), as
    recorded in results/corpus_index.json by checks/corpus_index.py, which computes it with
    `corpus_end_blocks` and refuses any later difference from the corpus. Raises if the chain is
    not recorded."""
    rec = json.loads(INDEX.read_text())["chains"]
    if chain not in rec:
        raise KeyError(f"{chain} is not in {INDEX.name}: run checks/corpus_index.py write")
    return int(rec[chain]["last_log_ts"])


def open_pairs(labels: pd.DataFrame, logs: pd.DataFrame, label: str):
    """Step-4 pairs of class attempt or success at 30 days, with their payouts after the poison.

    Returns (tp: int64 per pair, pay: DataFrame pair, ts, usd_F, usd_P sorted by pair and ts).
    """
    s = labels[labels[f"{label}_class"].isin(OPEN)].reset_index(drop=True)
    tp = pd.to_numeric(s[f"{label}_poison_ts"], errors="coerce")
    if tp.isna().any():
        raise ValueError(f"{int(tp.isna().sum())} {label} attempt/success pairs without a poison")
    inc = pd.DataFrame({"pair": np.arange(len(s)), "victim": s["victim"].str.lower(),
                        "lookalike": s["lookalike"].str.lower(),
                        "tp": tp.astype(np.int64)})
    pl = logs.assign(victim=logs["sender"].str.lower(), lookalike=logs["receiver"].str.lower())
    m = inc.merge(pl, on=["victim", "lookalike"], how="inner")
    m = m[m["ts"] > m["tp"]][["pair", "ts", "usd_F", "usd_P"]]
    return inc["tp"].to_numpy(), m.sort_values(["pair", "ts"]).reset_index(drop=True)


def window_stats(tp: np.ndarray, pay: pd.DataFrame, all_tp: np.ndarray, end: int,
                 w_s: int | None) -> dict:
    """One window (w_s seconds; None = to the end of the data) for one chain.

    tp: poison times of the step-4 attempt/success pairs; pay: their later payouts;
    all_tp: poison times of every attempt/success pair of the label (the denominator).
    """
    n = len(all_tp)
    lim = np.full(len(tp), end, dtype=np.int64) if w_s is None else tp + w_s
    pt = pay["ts"].to_numpy()
    inw = pt <= lim[pay["pair"].to_numpy()]
    succ = np.zeros(len(tp), dtype=bool)
    succ[pay["pair"].to_numpy()[inw]] = True
    out = {"successes": int(succ.sum()),
           "loss_F_usd": round(float(pay["usd_F"].to_numpy()[inw].sum()), 2),
           "loss_P_usd": round(float(np.nan_to_num(pay["usd_P"].to_numpy()[inw]).sum()), 2),
           "pairs": n}
    out["per_100k"] = round(1e5 * out["successes"] / n, 4) if n else None
    if w_s is None:
        return out
    cens_all = all_tp + w_s > end
    cens_succ = int((succ & (tp + w_s > end)).sum())
    n_cens = int(cens_all.sum())
    obs_s = int(succ.sum()) - cens_succ
    obs_n = n - n_cens
    lo, hi = end - w_s - RECENT_D * DAY, end - w_s
    rec_n = int(((all_tp > lo) & (all_tp <= hi)).sum())
    rec_s = int((succ & (tp > lo) & (tp <= hi)).sum())
    rate_rec = rec_s / rec_n if rec_n else None
    out["censoring"] = {
        "pairs_window_not_covered": n_cens,
        "successes_already_observed": cens_succ,
        "attempts_that_might_convert": n_cens - cens_succ,
        "fully_observed": {"pairs": obs_n, "successes": obs_s,
                           "rate": round(obs_s / obs_n, 10) if obs_n else None,
                           "wilson95": wilson(obs_s, obs_n)},
        "estimate": {"assumption": f"censored attempts convert at the rate of the fully observed "
                                   f"pairs poisoned in the {RECENT_D} days before E - W",
                     "recent_pairs": rec_n, "recent_successes": rec_s,
                     "recent_rate": None if rate_rec is None else round(rate_rec, 10),
                     "expected_further_successes":
                         None if rate_rec is None else round((n_cens - cens_succ) * rate_rec, 3),
                     "bound_every_censored_attempt_converts": n_cens - cens_succ}}
    return out


def delays(tp: np.ndarray, pay: pd.DataFrame) -> np.ndarray:
    """Seconds from poison to first later payout, for the pairs that have one."""
    first = pay.groupby("pair")["ts"].min()
    return first.to_numpy() - tp[first.index.to_numpy()]


def delay_summary(d: np.ndarray) -> dict:
    return {"pairs": int(len(d)),
            "median_s": None if not len(d) else float(np.median(d)),
            "share_within": {k: round(float((d <= s).mean()), 6) if len(d) else None
                             for k, s in DELAYS}}


def run(chains=L.CHAINS) -> dict:
    res = {"design": "docs/WP2D_DESIGN_WINDOW.md", "windows_days": list(WINDOWS_D),
           "recent_days": RECENT_D, "losses": "floors: F stablecoins at $1, P F plus WETH",
           "end_of_data": {}, "labels": {lab: {} for lab in L.LABELS}}
    pooled = {lab: {"rows": [], "delays": []} for lab in L.LABELS}
    for chain in chains:
        end = corpus_end(chain)
        res["end_of_data"][chain] = {"ts": end, "utc": D.utc(end)}
        pricer = D.load_pricer(chain)
        labels = pd.read_csv(RESULTS / f"relabel_{chain}_labels.csv", dtype={"victim": str,
                                                                              "lookalike": str})
        logs = pd.read_csv(RESULTS / f"relabel_{chain}_logs.csv", dtype=str)
        logs = logs[logs["kind"] == "payout"].copy()
        logs["ts"] = logs["ts"].astype(np.int64)
        if int(logs["ts"].max()) > end:
            raise ValueError(f"{chain}: a payout falls after the end of the data")
        logs = L.value_logs(logs, pricer)
        wp2b = json.loads((RESULTS / f"wp2b_{chain}.json").read_text())
        cols = [f"{lab}_{x}" for lab in L.LABELS for x in ("code", "poison_ts")]
        pairs = pq.read_table(WORK / chain / "wp2b_pairs.parquet", columns=cols).to_pandas()
        for lab in L.LABELS:
            code = pairs[f"{lab}_code"].to_numpy()
            all_tp = pairs[f"{lab}_poison_ts"].to_numpy()[
                (code == CODE["poisoning_success"]) | (code == CODE["poisoning_attempt"])]
            want = wp2b[lab]["poisoning_success"] + wp2b[lab]["poisoning_attempt"]
            if len(all_tp) != want:
                raise ValueError(f"{chain} {lab}: {len(all_tp)} attempt/success pairs, WP2b {want}")
            tp, pay = open_pairs(labels, logs, lab)
            chain_res = {"windows": {}}
            for wd in (*WINDOWS_D, None):
                ws = None if wd is None else wd * DAY
                chain_res["windows"]["end" if wd is None else str(wd)] = window_stats(
                    tp, pay, all_tp, end, ws)
            w30 = chain_res["windows"]["30"]
            ref = labels[labels[f"{lab}_class"] == "poisoning_success"]
            if (w30["successes"] != len(ref) or w30["successes"] != L.EXPECTED[lab][chain]
                    or abs(w30["loss_F_usd"] - round(float(ref[f"{lab}_usd"].sum()), 2)) > 0.01):
                raise ValueError(f"{chain} {lab}: W = 30 does not reproduce the label file")
            d = delays(tp, pay)
            chain_res["delay_to_first_payout"] = delay_summary(d)
            res["labels"][lab][chain] = chain_res
            pooled[lab]["rows"].append(chain_res)
            pooled[lab]["delays"].append(d)
    for lab in L.LABELS:
        res["labels"][lab]["pooled"] = pool(pooled[lab]["rows"], pooled[lab]["delays"])
    return res


def pool(rows: list[dict], ds: list[np.ndarray]) -> dict:
    """Sum counts and losses over chains; rates recomputed from the sums."""
    out = {"note": "sum over the three chains, not over independent actors", "windows": {}}
    for w in rows[0]["windows"]:
        ws = [r["windows"][w] for r in rows]
        s = {k: (sum(x[k] for x in ws) if "loss" not in k else round(sum(x[k] for x in ws), 2))
             for k in ("successes", "loss_F_usd", "loss_P_usd", "pairs")}
        s["per_100k"] = round(1e5 * s["successes"] / s["pairs"], 4)
        if "censoring" in ws[0]:
            c = [x["censoring"] for x in ws]
            fo_n = sum(x["fully_observed"]["pairs"] for x in c)
            fo_s = sum(x["fully_observed"]["successes"] for x in c)
            exp = [x["estimate"]["expected_further_successes"] for x in c]
            s["censoring"] = {
                "pairs_window_not_covered": sum(x["pairs_window_not_covered"] for x in c),
                "successes_already_observed": sum(x["successes_already_observed"] for x in c),
                "attempts_that_might_convert": sum(x["attempts_that_might_convert"] for x in c),
                "fully_observed": {"pairs": fo_n, "successes": fo_s,
                                   "rate": round(fo_s / fo_n, 10), "wilson95": wilson(fo_s, fo_n)},
                "estimate": {"expected_further_successes":
                             None if None in exp else round(sum(exp), 3)}}
        out["windows"][w] = s
    out["delay_to_first_payout"] = delay_summary(np.concatenate(ds))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(RESULTS / "wp2d_window.json"))
    a = ap.parse_args(argv)
    Path(a.out).write_text(json.dumps(run(), indent=1) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
