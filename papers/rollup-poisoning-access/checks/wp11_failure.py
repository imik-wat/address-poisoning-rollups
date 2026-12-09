"""WP11: compile the failure mode of the full-history payout label (docs/WP11_DESIGN.md, 1-5).

Purpose: one record of what label D0 (the detection pipeline's) counts and the time-respecting, signer-checked
label (D2) removes, from committed results only.

Inputs (results/ of this tree): relabel_<chain>.json and _labels.csv (step 4), wp2b_<chain>.json,
wp11_removed.json, signers_<chain>_pairs.csv, families_<chain>.json, lookahead_<chain>.json.
Output: results/wp11_failure.json, aggregates only.

Failure modes: raises if step 4's D0, D1 or D2 successes differ from WP2b's, if a removed D0
success has no signer record, or on a missing input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402

CHAINS = ("arbitrum-one", "optimism", "base")
SUCCESS = "poisoning_success"
LABELS = ("d0", "d1", "d2")


def _j(name: str) -> dict:
    p = STACK_RESULTS / name
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def delay_summary(seconds: np.ndarray) -> dict:
    """Median and quartiles of delays in seconds, with shares within 10 minutes and 1 hour."""
    s = np.asarray(seconds, dtype=float)
    if not len(s):
        return {"n": 0}
    q = np.quantile(s, [0.25, 0.5, 0.75])
    return {"n": int(len(s)), "q25_s": float(q[0]), "median_s": float(q[1]), "q75_s": float(q[2]),
            "share_within_10min": round(float((s <= 600).mean()), 6),
            "share_within_1h": round(float((s <= 3600).mean()), 6)}


def crosscheck(chain: str, rel: dict, wp2b: dict) -> None:
    for d in LABELS:
        a, b = rel[d]["successes"], wp2b[d]["poisoning_success"]
        if a != b:
            raise ValueError(f"{chain} {d}: step 4 has {a} successes, WP2b {b}")


def chain_block(chain: str) -> dict:
    rel, wp2b = _j(f"relabel_{chain}.json"), _j(f"wp2b_{chain}.json")
    crosscheck(chain, rel, wp2b)
    lab = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    sig = pd.read_csv(STACK_RESULTS / f"signers_{chain}_pairs.csv", dtype=str,
                      usecols=["victim", "lookalike", "zero_signer"])
    d0s = lab[lab["d0_class"] == SUCCESS].merge(sig, on=["victim", "lookalike"], how="left")
    if d0s["zero_signer"].isna().any():
        raise ValueError(f"{chain}: {int(d0s['zero_signer'].isna().sum())} D0 successes "
                         f"without a signer record")
    removed_v = d0s[(d0s["d2_class"] != SUCCESS) & (d0s["zero_signer"] == "victim")]
    d2s = lab[lab["d2_class"] == SUCCESS]
    dl = lambda df, d: (df[f"{d}_payout_ts"].astype(float) - df[f"{d}_poison_ts"].astype(float))
    fam, la = _j(f"families_{chain}.json"), _j(f"lookahead_{chain}.json")
    return {
        "labels": {d: {"successes": rel[d]["successes"], "victims": rel[d]["victims"],
                       "floor_usd": rel[d]["stable_usd"]} for d in LABELS},
        "attack_pair_classes_wp2b": {d: wp2b[d] for d in LABELS},
        "self_pairs_among_d0_successes": int((d0s["victim"] == d0s["lookalike"]).sum()),
        "delay_d0_poison_to_payment_removed_victim_signed": delay_summary(dl(removed_v, "d0")),
        "delay_d2_poison_to_payment_d2_successes": delay_summary(dl(d2s, "d2")),
        "families": {"by_class": fam["by_class"],
                     "by_class_and_lookahead": fam["by_class_and_lookahead"],
                     "note": "mechanical classes; their reading waits for the WP2c sample"},
        "lookahead_d0_successes": la["status_counts"]}


def run() -> dict:
    res = {"design": "docs/WP11_DESIGN.md", "removed": _j("wp11_removed.json"), "chains": {}}
    for c in CHAINS:
        res["chains"][c] = chain_block(c)
    res["sum_over_chains"] = {
        d: {"successes": sum(res["chains"][c]["labels"][d]["successes"] for c in CHAINS),
            "floor_usd": round(sum(res["chains"][c]["labels"][d]["floor_usd"] for c in CHAINS), 2)}
        for d in LABELS}
    res["sum_over_chains"]["self_pairs_among_d0_successes"] = sum(
        res["chains"][c]["self_pairs_among_d0_successes"] for c in CHAINS)
    res["sum_over_chains"]["note"] = "sum over the three chains, not over independent actors"
    return res


def main() -> int:
    (STACK_RESULTS / "wp11_failure.json").write_text(json.dumps(run(), indent=1) + "\n")
    print("wrote results/wp11_failure.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
