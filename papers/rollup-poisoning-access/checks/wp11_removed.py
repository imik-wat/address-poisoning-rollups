"""What the corrected label removes from the D0 successes (plan WP11).

Purpose: one traceable count of the D0 successes (the detection pipeline's label) that are not D2 successes, split by the
D2 class they receive and by the signer of their D0 poison, for D2 (any 4/4 match, the label of
the paper) and D2b (the detector's recorded best match only, the first version of step 4).

Inputs (all committed): results/relabel_<chain>_labels.csv (checks/relabel_time_respecting.py)
and results/signers_<chain>_pairs.csv (checks/classify_transactions.py: zero_signer of the D0
poison of every D0 success). Output: results/wp11_removed.json.

Failure modes: raises if a D0 success has no signer record or the D0 classes differ from the
pipeline's classes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402

CHAINS = ("arbitrum-one", "optimism", "base")
SUCCESS = "poisoning_success"


def removed(lab: pd.DataFrame, signers: pd.DataFrame, d: str) -> dict:
    """Counts for definition d ('d2' or 'd2b') on one chain."""
    if (lab["pipeline_class"] != lab["d0_class"]).any():
        raise ValueError("D0 differs from the pipeline class")
    s = lab[lab["d0_class"] == SUCCESS].merge(
        signers[["victim", "lookalike", "zero_signer"]], on=["victim", "lookalike"], how="left")
    if s["zero_signer"].isna().any():
        raise ValueError(f"{int(s['zero_signer'].isna().sum())} D0 successes without a signer")
    gone = s[s[f"{d}_class"] != SUCCESS]
    return {"d0_successes": int(len(s)),
            "kept": int(len(s) - len(gone)),
            "removed": int(len(gone)),
            "removed_with_victim_signed_d0_poison": int((gone["zero_signer"] == "victim").sum()),
            "d0_successes_with_victim_signed_d0_poison": int((s["zero_signer"] == "victim").sum()),
            "removed_by_new_class": {k: int(v) for k, v in gone[f"{d}_class"].value_counts().items()},
            "successes_from_d0_attempts": int(((lab["d0_class"] != SUCCESS) &
                                                 (lab[f"{d}_class"] == SUCCESS)).sum()),
            "successes": int((lab[f"{d}_class"] == SUCCESS).sum())}


def main() -> None:
    out = {"definitions": {"d2": "any X != L of L's 4/4 display key known before the poison; "
                                 "not victim-signed; V != L",
                           "d2b": "as d2 with the detector's recorded best match only"},
           "chains": {}, "sum_over_chains": {}}
    for c in CHAINS:
        lab = pd.read_csv(STACK_RESULTS / f"relabel_{c}_labels.csv", dtype={"victim": str,
                                                                          "lookalike": str})
        sg = pd.read_csv(STACK_RESULTS / f"signers_{c}_pairs.csv", dtype=str)
        out["chains"][c] = {d: removed(lab, sg, d) for d in ("d2", "d2b")}
    for d in ("d2", "d2b"):
        tot: dict = {}
        for c in CHAINS:
            for k, v in out["chains"][c][d].items():
                if isinstance(v, dict):
                    sub = tot.setdefault(k, {})
                    for kk, vv in v.items():
                        sub[kk] = sub.get(kk, 0) + vv
                else:
                    tot[k] = tot.get(k, 0) + v
        out["sum_over_chains"][d] = tot
    (STACK_RESULTS / "wp11_removed.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["sum_over_chains"], indent=2))


if __name__ == "__main__":
    main()
