"""The audit of WP2c as a table: the script's verdict against the final verdict (descriptive).

Purpose: results/wp2c.json gives the number of audited items whose final verdict differs from the
script's; a reader asked in which direction. This script tabulates the audited items by the
script's verdict and the final verdict, with and without the seen items. It reuses the analysis of
checks/wp2c_analyse.py (final verdicts of A1.5) and changes no figure of record.

Inputs: as wp2c_analyse.main (WORK key, mechanical answers, routes, the two main forms, consensus).
Output: results/wp2c_audit_matrix.json. Failure modes: those of wp2c_analyse.final_verdicts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2c_analyse as A  # noqa: E402
import wp2c_items as I  # noqa: E402


def matrix(df: pd.DataFrame) -> dict:
    """{script verdict: {final verdict: count}} over the audited items of df."""
    a = df[df["audit"].astype(str).str.lower().eq("true")]
    return {m: {f: int(((a["mechanical"] == m) & (a["final"] == f)).sum()) for f in A.CATS}
            for m in A.CATS}


def largest(s: pd.DataFrame, seen: pd.Series) -> dict:
    """The D2 success with the largest floor: who read it and what each gave."""
    i = pd.to_numeric(s["floor_usd"], errors="raise").idxmax()
    x = s.loc[i]
    def v(c):
        return None if pd.isna(x[c]) else str(x[c])
    return {"floor_usd": float(x["floor_usd"]), "chain": str(x["chain"]), "seen": bool(seen.loc[i]),
            "final": str(x["final"]), "final_source": str(x["final_source"]),
            "script": str(x["mechanical"]), "rater1": v("rater1"), "rater2": v("rater2_v")}


def main() -> None:
    W = I.WORK
    key = pd.read_csv(W / "key.csv", dtype={"item": str})
    mech = pd.concat([pd.read_csv(W / c / "mechanical.csv", dtype=str) for c in I.CHAINS])
    routes = pd.read_csv(W / "routes.csv", dtype={"item": str})
    f1, f2 = A.main_forms(W)
    df = A.final_verdicts(key, mech, routes, pd.read_csv(f1, dtype=str), pd.read_csv(f2, dtype=str),
                          pd.read_csv(W / "consensus.csv", dtype=str))
    seen = df["seen"].astype(str).str.lower().eq("true") | df["item"].isin(A.SEEN_DURING_BUILD)
    res = {"note": "rows: the script's verdict; columns: the final verdict (A1.5)",
           "all": matrix(df), "without_seen": matrix(df[~seen]),
           "largest_success": largest(df[df["stratum"] == "S"], seen)}
    (I.STACK_RESULTS / "wp2c_audit_matrix.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
