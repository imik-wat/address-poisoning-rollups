"""Whether the three success labels are nested in the data (D2 within D1 within D0).

Purpose: the definitions allow a D2 success that is not a D1 success (D2's poison may be a later
log than D1's); readers asked whether this happens, because the strata of removed pairs add up to
the difference of the D0 and D2 counts. Inputs: results/relabel_<chain>_labels.csv (step 4).
Output: results/label_nesting.json. Failure modes: raises on a missing input.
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
LABELS = ("d0", "d1", "d2")


def nesting(df: pd.DataFrame) -> dict:
    s = {l: set(zip(df.loc[df[f"{l}_class"] == "poisoning_success", "victim"],
                    df.loc[df[f"{l}_class"] == "poisoning_success", "lookalike"])) for l in LABELS}
    return {"successes": {l: len(s[l]) for l in LABELS},
            "d2_not_d1": len(s["d2"] - s["d1"]), "d2_not_d0": len(s["d2"] - s["d0"]),
            "d1_not_d0": len(s["d1"] - s["d0"])}


def main() -> None:
    res = {c: nesting(pd.read_csv(STACK_RESULTS / f"relabel_{c}_labels.csv", dtype=str)) for c in CHAINS}
    (STACK_RESULTS / "label_nesting.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
