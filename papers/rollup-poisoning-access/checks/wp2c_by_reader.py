"""The WP2c audit against each reader, and the removed pairs with undecided verdicts counted both ways.

Purpose
-------
Two descriptive answers, neither fixed by the protocol and neither changing a figure of record:

1. The audit of the protocol compares the script's verdict with the final verdict (A1.5), which is
   Rater 1's alone on items Rater 2 did not read. Here the audited items are compared with each
   reader's own verdict before discussion, separately: all audited items against Rater 1, the
   audited items Rater 2 read against Rater 2, and the same for the audited items the script judged
   poisoning (the population of the bound of Amendment 10, A10.2).
2. The estimate of poisonings among the 4,090 removed pairs (`wp2c_analyse.correction_error`)
   counts an undecided verdict as not poisoning. Here the same estimate is also given with an
   undecided verdict counted as poisoning (Wilson bounds per sampled stratum, census strata exact).

Inputs: as wp2c_analyse.main (WORK key, mechanical answers, routes, the two main forms, consensus);
the model reader's verdicts are not read. Output: results/wp2c_by_reader.json (aggregates only).
Failure modes: those of wp2c_analyse.final_verdicts; raises if an audited item lacks Rater 1's
verdict or if the removed strata do not have the sizes of the protocol.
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


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1"])


def compare(a: pd.DataFrame, col: str) -> dict:
    """Script verdict against the verdict in `col` over the rows of `a` that have one."""
    g = a[a[col].notna()]
    k = int((g["mechanical"] != g[col]).sum())
    tab = {m: {v: int(((g["mechanical"] == m) & (g[col] == v)).sum()) for v in A.CATS}
           for m in A.CATS}
    return {"items": int(len(g)), "differ": k,
            "differ_wilson_95": list(A.wilson(k, len(g))) if len(g) else None,
            "table_script_by_reader": tab}


def audit_by_reader(df: pd.DataFrame) -> dict:
    a = df[_true(df["audit"])]
    if a["rater1"].isna().any():
        raise ValueError("an audited item lacks Rater 1's verdict")
    p = a[a["mechanical"] == "P"]
    both = _true(a["rater2"])
    return {"audit_items": int(len(a)), "read_by_both": int(both.sum()),
            "read_by_rater1_only": int((~both).sum()),
            "by_stratum": {s: int((a["stratum"] == s).sum()) for s in sorted(a["stratum"].unique())},
            "vs_final": compare(a, "final"), "vs_rater1": compare(a, "rater1"),
            "vs_rater2": compare(a, "rater2_v"),
            "script_P": {"items": int(len(p)), "read_by_both": int(_true(p["rater2"]).sum()),
                         "vs_final": compare(p, "final"), "vs_rater1": compare(p, "rater1"),
                         "vs_rater2": compare(p, "rater2_v")}}


def removed_both_ways(df: pd.DataFrame, col: str = "final") -> dict:
    """Poisonings among the removed pairs with U counted as not poisoning and as poisoning."""
    out = {}
    for mode, hit in (("undecided_as_not", ("P",)), ("undecided_as_poisoning", ("P", "U"))):
        est = lo = hi = 0.0
        per = {}
        for st, size in A.REMOVED_SIZES.items():
            g = df[df["stratum"] == st]
            n = len(g)
            if n == 0 or n > size:
                raise ValueError(f"stratum {st}: {n} items read against size {size}")
            k = int(g[col].isin(hit).sum())
            w = A.wilson(k, n)
            census = n == size
            per[st] = {"read": n, "count": k, "size": size, "census": census, "wilson_95": list(w)}
            est += size * k / n
            lo += k if census else size * w[0]
            hi += k if census else size * w[1]
        out[mode] = {"point": est, "conservative_95": [lo, hi], "strata": per}
    out["removed"] = sum(A.REMOVED_SIZES.values())
    return out


def analyse(df: pd.DataFrame, seen: pd.Series) -> dict:
    return {label: {"audit_by_reader": audit_by_reader(sub), "removed_both_ways": removed_both_ways(sub)}
            for label, sub in (("all", df), ("without_seen", df[~seen]))}


def main() -> None:
    W = I.WORK
    key = pd.read_csv(W / "key.csv", dtype={"item": str})
    mech = pd.concat([pd.read_csv(W / c / "mechanical.csv", dtype=str) for c in I.CHAINS])
    routes = pd.read_csv(W / "routes.csv", dtype={"item": str})
    f1, f2 = A.main_forms(W)
    df = A.final_verdicts(key, mech, routes, pd.read_csv(f1, dtype=str), pd.read_csv(f2, dtype=str),
                          pd.read_csv(W / "consensus.csv", dtype=str))
    seen = _true(df["seen"]) | df["item"].isin(A.SEEN_DURING_BUILD)
    res = {"note": "descriptive, not fixed by the protocol; the audit against each reader's own verdict before "
                   "discussion, and the removed pairs with undecided verdicts counted both ways",
           **analyse(df, seen)}
    (I.STACK_RESULTS / "wp2c_by_reader.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["all"], indent=1))


if __name__ == "__main__":
    main()
