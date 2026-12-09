"""Stratum F: the readers' verdicts recomputed with the script's answer to Q2 (post hoc).

Purpose
-------
A sensitivity analysis added after the F verdicts were known (6 Dec 2026); it is not part of the
protocol and changes no verdict of record (`results/wp2c.json` keeps the verdicts of A9.4). Of the
F pairs judged not poisoning, most rest on a reader's "yes" to Q2 (relationship before the
payment) where the script answered "no". The rows those answers cite are classified here from the
dossiers: a log of a token outside the registry, a zero-value log, or a value transfer. The
readers' instructions count only the last as value (`wp2c_reader/instructions.md`, Definitions).

The recomputation: each reader's verdict is the rule of section 5 (`wp2c_rules.verdict`) applied to
that reader's own answers with Q2 replaced by the script's answer. An item keeps its final verdict
when neither reader's verdict changes; otherwise it takes the two recomputed verdicts where they
agree and is undecided where they differ (no discussion was held on recomputed answers).

Inputs (WORK/f): key.csv, <chain>/mechanical.csv, the two F forms, consensus.csv, dossiers/*.md.
Output: results/wp2c_f_q2.json. Pure functions below; `main` only reads and writes.

Failure modes: raises if a reader's verdict departs from the rule on that reader's own answers
(the recomputation would then not describe that reader), if an answer is not yes / no / unclear,
or if a cited Q2 row is not found in a log table of the item's dossier.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2c_analyse as A  # noqa: E402
import wp2c_items as I  # noqa: E402
import wp2c_rules as R  # noqa: E402

QS = ("q1", "q2", "q3", "q4", "q5", "q6")
OUTSIDE, ZERO, VALUE = "token outside the registry", "zero-value", "value transfer"
CHAINS = ("arbitrum-one", "optimism")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def row_class(text: str, rid: str) -> str:
    """Class of row `rid` in a dossier's log tables (columns id, token, amount). Raises if absent."""
    cols = None
    for ln in text.split("\n"):
        if not ln.startswith("|"):
            cols = None
            continue
        cells = _cells(ln)
        if cols is None:
            cols = {c: i for i, c in enumerate(cells)} if {"id", "token", "amount"} <= set(cells) else {}
            continue
        if not cols or all(set(c) <= {"-"} for c in cells) or cells[cols["id"]] != rid:
            continue
        if cells[cols["token"]].startswith("not in registry"):
            return OUTSIDE
        if cells[cols["amount"]].startswith("0 (zero-value)"):
            return ZERO
        return VALUE
    raise ValueError(f"row {rid} not found in a log table of the dossier")


def cited(rows) -> list[str]:
    return [r for r in re.split(r"[;,\s]+", str(rows if isinstance(rows, str) else "")) if r]


def rule_verdict(answers: dict, q2: str | None = None) -> str:
    a = {q: str(answers[q]) for q in QS}
    if q2 is not None:
        a["q2"] = q2
    return R.verdict(*(a[q] for q in QS))


def check_rule(form: pd.DataFrame, name: str) -> None:
    for _, r in form.iterrows():
        if rule_verdict(r) != str(r["verdict_given"]):
            raise ValueError(f"{name}, {r['item']}: verdict departs from the rule on its answers")


def recompute(key, mech, f1, f2, cons) -> pd.DataFrame:
    """Final verdicts of A9.4 beside the verdicts with the script's Q2 (column `final_q2_script`)."""
    check_rule(f1, "reader 1")
    check_rule(f2, "reader 2")
    df = A.final_f(key, mech[["item", "verdict"]], f1, f2, cons)
    m, a, b = (x.set_index("item") for x in (mech, f1, f2))
    new = []
    for it, fin in zip(df["item"], df["final"]):
        q2 = str(m.at[it, "q2"])
        r = [rule_verdict(f.loc[it], q2) for f in (a, b)]
        given = [str(a.at[it, "verdict_given"]), str(b.at[it, "verdict_given"])]
        new.append(fin if r == given else (r[0] if r[0] == r[1] else "U"))
    return df.assign(final_q2_script=new)


def q2_departures(df, mech, forms: dict, dossiers: dict) -> dict:
    """Items judged not poisoning where a reader answered Q2 yes and the script did not, with the
    classes of the rows those answers cite."""
    m = mech.set_index("item")
    nset = set(df.loc[df["final"] == "N", "item"])
    items, by_reader = {}, {}
    for name, f in forms.items():
        for _, r in f.iterrows():
            it = r["item"]
            if it in nset and str(r["q2"]) == R.YES and str(m.at[it, "q2"]) != R.YES:
                cls = sorted({row_class(dossiers[it], rid) for rid in cited(r.get("q2_rows"))})
                items.setdefault(it, set()).update(cls)
                by_reader[name] = by_reader.get(name, 0) + 1
    cls = {k: sorted(v) for k, v in items.items()}
    return {"items": len(cls), "by_reader": by_reader,
            "citing_outside_registry": sum(OUTSIDE in v for v in cls.values()),
            "citing_only_zero_value": sum(v == [ZERO] for v in cls.values()),
            "citing_value_transfer": sum(VALUE in v for v in cls.values())}


def analyse(key, mech, f1, f2, cons, dossiers: dict) -> dict:
    df = recompute(key, mech, f1, f2, cons)
    seen = df["seen"].astype(str).str.lower().eq("true")
    trans = df[df["final"] != df["final_q2_script"]]
    fl = pd.to_numeric(df["floor_usd"], errors="raise")
    top = df.loc[fl.idxmax()]
    return {
        "note": "post hoc sensitivity (6 Dec 2026); the verdicts of record are those of wp2c.json",
        "items": int(len(df)),
        "final_N": int((df["final"] == "N").sum()),
        "q2_yes_script_not": q2_departures(df, mech, {"reader 1": f1, "reader 2": f2}, dossiers),
        "changed": int(len(trans)),
        "transitions": {f"{a}->{b}": int(n) for (a, b), n in
                        trans.groupby(["final", "final_q2_script"]).size().items()},
        "all": A.precision(df, "final_q2_script", "F", CHAINS),
        "without_seen": A.precision(df[~seen], "final_q2_script", "F", CHAINS),
        "largest_floor_item": {"floor_usd": float(fl.max()), "final": str(top["final"]),
                               "final_q2_script": str(top["final_q2_script"])},
    }


def main() -> None:
    F = I.WORK / "f"
    key = pd.read_csv(F / "key.csv", dtype={"item": str})
    mech = pd.concat([pd.read_csv(p, dtype=str) for p in sorted(F.glob("*/mechanical.csv"))])
    f1 = pd.read_csv(F / "raters" / "f_rater1" / "f_verdicts_rater1.csv", dtype=str)
    f2 = pd.read_csv(F / "raters" / "f_rater2" / "f_verdicts_rater2.csv", dtype=str)
    cons = pd.read_csv(F / "consensus.csv", dtype=str)
    dossiers = {it: (F / "dossiers" / f"{it}.md").read_text() for it in key["item"]}
    res = analyse(key, mech, f1, f2, cons, dossiers)
    (I.STACK_RESULTS / "wp2c_f_q2.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("items", "final_N", "changed", "transitions")}, indent=2))


if __name__ == "__main__":
    main()
