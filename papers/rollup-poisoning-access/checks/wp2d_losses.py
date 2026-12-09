"""WP2d, first step: concentration of losses and a minimum-payout sweep (docs/WP2D_DESIGN.md).

Purpose
-------
Two measurements on the D2 label and on label D0 (the detection pipeline's):
  A3  share of the total loss carried by the k largest incidents (k = 1, 5, 10, ceil(1% n), 100)
      and by the largest victims (k = 1, 5, 10);
  A4  incidents that survive when payout transfers below T dollars are not counted
      (T = 1, 10, 100, 1,000, 10,000; per transfer, primary; per incident, secondary).

Inputs: results/relabel_<chain>_labels.csv and results/relabel_<chain>_logs.csv (step 4 of plan
section 2b), the registry and decimals of this worktree, and the Coinbase ETH-USD snapshot pinned
in WP2c Amendment 1 (through checks/wp2c_dossier.load_pricer, which checks its SHA-256).
Output: results/wp2d_losses.json, aggregates only (no address, no transaction hash).

Valuations: F = registry stablecoins at $1, every other token $0 (the measure of D0 and WP2b);
P = F plus WETH at the daily close; other registry tokens and tokens outside the registry are
unpriced (counted, never valued).

Failure modes: raises if the incident counts or the F totals differ from the label files, on a
payout log without a token, on a WETH day missing from the snapshot, and on a label file without
a pair's logs. Complexity: linear in the payout logs of the success pairs (about 23,000 rows).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2c_dossier as D  # noqa: E402  (load_pricer; puts analysis/ on sys.path)

RESULTS = HERE.parent / "results"
CHAINS = ("arbitrum-one", "optimism", "base")
LABELS = ("d2", "d0")
VALUATIONS = ("F", "P")
WINDOW_S = 30 * 24 * 3600            # labeling.PAYOUT_WINDOW_S, the label's own window
THRESHOLDS = (1, 10, 100, 1_000, 10_000)   # docs/WP2D_DESIGN.md, fixed before computing
TOP_INCIDENTS = (1, 5, 10, "1%", 100)
TOP_VICTIMS = (1, 5, 10)
EXPECTED = {"d2": {"arbitrum-one": 212, "optimism": 54, "base": 181},
            "d0": {"arbitrum-one": 2393, "optimism": 280, "base": 1864}}


# ----------------------------------------------------------------------------- valuation
def value_logs(logs: pd.DataFrame, pricer) -> pd.DataFrame:
    """Add usd_F (float), usd_P (float or NaN when unpriced) and priced (bool) to payout logs.

    logs: columns token, data (hex amount), ts. Raises on a missing token or a WETH log whose
    day the snapshot lacks. Pure apart from the pricer's lookups.
    """
    if logs["token"].isna().any():
        raise ValueError(f"{int(logs['token'].isna().sum())} payout logs without a token")
    f, p = [], []
    for tok, data, ts in zip(logs["token"].str.lower(), logs["data"], logs["ts"]):
        raw = int(data, 16)
        sym = pricer.symbols.get(tok)
        try:
            usd = pricer.usd(tok, raw, int(ts))
        except KeyError as e:
            raise ValueError(f"no price for the day of a {sym} log at ts {ts}") from e
        stable = sym in D.STABLE_SYMBOLS
        f.append(usd if stable else 0.0)
        p.append(np.nan if usd is None else usd)
    out = logs.copy()
    out["usd_F"] = np.asarray(f, dtype=float)
    out["usd_P"] = np.asarray(p, dtype=float)
    out["priced"] = ~np.isnan(out["usd_P"].to_numpy())
    return out


def incident_logs(labels: pd.DataFrame, logs: pd.DataFrame, label: str) -> pd.DataFrame:
    """Payout logs inside each success's window, with the incident's index and victim.

    labels: step-4 label file; logs: valued payout logs (sender = V, receiver = L).
    Returns one row per (incident, log) with columns incident, victim, usd_F, usd_P, priced.
    Raises if a success has no payout log in its window (it would not be a success).
    """
    s = labels[labels[f"{label}_class"] == "poisoning_success"].reset_index(drop=True)
    inc = pd.DataFrame({"incident": np.arange(len(s)), "victim": s["victim"].str.lower(),
                        "lookalike": s["lookalike"].str.lower(),
                        "poison_ts": s[f"{label}_poison_ts"].astype(float).astype(np.int64)})
    pl = logs.assign(victim=logs["sender"].str.lower(), lookalike=logs["receiver"].str.lower())
    m = inc.merge(pl, on=["victim", "lookalike"], how="left")
    ts = m["ts"].to_numpy(dtype=float)
    keep = (ts > m["poison_ts"]) & (ts <= m["poison_ts"] + WINDOW_S)
    m = m[keep.to_numpy()]
    missing = set(inc["incident"]) - set(m["incident"])
    if missing:
        raise ValueError(f"{len(missing)} {label} successes without a payout log in the window")
    return m[["incident", "victim", "usd_F", "usd_P", "priced"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- A3
def top_k(k, n: int) -> int:
    return math.ceil(n / 100) if k == "1%" else int(k)


def concentration(loss: np.ndarray, victim: np.ndarray) -> dict:
    """A3 for one set of incidents: loss per incident and the victim of each.

    Shares are of the total; a k at or above n gives share 1.0 with "all": True.
    """
    loss = np.asarray(loss, dtype=float)
    n, total = len(loss), float(loss.sum())
    srt = np.sort(loss)[::-1]
    out = {"incidents": n, "total_usd": round(total, 2),
           "incidents_with_zero_loss": int((loss == 0).sum()),
           "median_usd": round(float(np.median(loss)), 2) if n else None,
           "top_incidents": [], "top_victims": []}
    for k in TOP_INCIDENTS:
        kk = top_k(k, n)
        sh = float(srt[:kk].sum() / total) if total > 0 else None
        out["top_incidents"].append({"k": k, "incidents": kk, "all": kk >= n,
                                     "share": None if sh is None else round(sh, 6)})
    byv = pd.Series(loss).groupby(np.asarray(victim)).sum().sort_values(ascending=False)
    out["victims"] = int(len(byv))
    for k in TOP_VICTIMS:
        top = float(byv.iloc[:k].sum())
        out["top_victims"].append({
            "k": k, "all": k >= len(byv),
            "share": round(top / total, 6) if total > 0 else None,
            "total_without_usd": round(total - top, 2)})
    return out


# ----------------------------------------------------------------------------- A4
def sweep(il: pd.DataFrame, n_incidents: int, val: str) -> list[dict]:
    """A4 for one valuation: il = incident_logs rows; returns one dict per threshold (0 first)."""
    v = il[f"usd_{val}"].fillna(0.0).to_numpy()
    inc = il["incident"].to_numpy()
    full = pd.Series(v).groupby(inc).sum().reindex(range(n_incidents), fill_value=0.0)
    rows = []
    for t in (0, *THRESHOLDS):
        counted = v >= t if t > 0 else v > 0
        per_t = pd.Series(np.where(counted, v, 0.0)).groupby(inc).sum().reindex(
            range(n_incidents), fill_value=0.0)
        alive_t = pd.Series(counted).groupby(inc).any().reindex(range(n_incidents),
                                                                 fill_value=False)
        alive_i = full >= t if t > 0 else full > 0
        rows.append({
            "threshold_usd": t,
            "per_transfer": {"incidents": int(alive_t.sum()),
                             "share_of_incidents": round(float(alive_t.mean()), 6)
                             if n_incidents else None,
                             "loss_usd": round(float(per_t.sum()), 2)},
            "per_incident": {"incidents": int(alive_i.sum()),
                             "share_of_incidents": round(float(alive_i.mean()), 6)
                             if n_incidents else None,
                             "loss_usd": round(float(full[alive_i].sum()), 2)}})
    return rows


# ----------------------------------------------------------------------------- run
def summarise(il: pd.DataFrame, n: int) -> dict:
    out = {"unpriced_logs": int((~il["priced"]).sum()),
           "incidents_with_unpriced_log": int(il.loc[~il["priced"], "incident"].nunique())}
    victims = il.groupby("incident")["victim"].first().reindex(range(n)).to_numpy()
    for val in VALUATIONS:
        loss = il.groupby("incident")[f"usd_{val}"].sum(min_count=0).fillna(0.0)
        loss = loss.reindex(range(n), fill_value=0.0).to_numpy()
        out[val] = {"concentration": concentration(loss, victims),
                    "sweep": sweep(il, n, val)}
    return out


def run(chains=CHAINS) -> dict:
    res = {"design": "docs/WP2D_DESIGN.md", "window_days": WINDOW_S // 86_400,
           "thresholds_usd": list(THRESHOLDS),
           "valuations": {"F": "registry stablecoins at $1, other tokens $0",
                          "P": "F plus WETH at the Coinbase ETH-USD daily close "
                               "(snapshot of WP2c Amendment 1)"},
           "labels": {}}
    pooled = {lab: [] for lab in LABELS}
    for chain in chains:
        pricer = D.load_pricer(chain)
        labels = pd.read_csv(RESULTS / f"relabel_{chain}_labels.csv", dtype={"victim": str,
                                                                              "lookalike": str})
        logs = pd.read_csv(RESULTS / f"relabel_{chain}_logs.csv", dtype=str)
        logs = logs[logs["kind"] == "payout"].copy()
        logs["ts"] = logs["ts"].astype(np.int64)
        logs = value_logs(logs, pricer)
        for lab in LABELS:
            n = int((labels[f"{lab}_class"] == "poisoning_success").sum())
            if n != EXPECTED[lab][chain]:
                raise ValueError(f"{chain} {lab}: {n} successes, expected {EXPECTED[lab][chain]}")
            il = incident_logs(labels, logs, lab)
            ref = round(float(labels.loc[labels[f"{lab}_class"] == "poisoning_success",
                                         f"{lab}_usd"].sum()), 2)
            got = round(float(il["usd_F"].sum()), 2)
            if abs(ref - got) > 0.01:
                raise ValueError(f"{chain} {lab}: F total {got} differs from the label file {ref}")
            res["labels"].setdefault(lab, {})[chain] = summarise(il, n)
            off = sum(len(x[1]) for x in pooled[lab])
            pooled[lab].append((il.assign(incident=il["incident"] + off), range(n)))
    for lab in LABELS:
        il = pd.concat([x[0] for x in pooled[lab]], ignore_index=True)
        n = sum(len(x[1]) for x in pooled[lab])
        s = summarise(il, n)
        s["note"] = ("sum over the three chains, not over independent actors; a victim is an "
                     "address, so one address with successes on two chains is one victim")
        res["labels"][lab]["pooled"] = s
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(RESULTS / "wp2d_losses.json"))
    a = ap.parse_args(argv)
    res = run()
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
