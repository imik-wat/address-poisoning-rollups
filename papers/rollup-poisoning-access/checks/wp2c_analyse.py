"""WP2c analysis fixed in advance (docs/WP2C_PROTOCOL.md sections 6, 7 and Amendment 1).

Purpose
-------
From the sealed key, the mechanical answers, the routes, the raters' forms, the consensus and the
model reader's verdicts, compute every quantity the protocol fixes: final verdicts (A1.5), the
precision of D2 on S with its bounds, per chain and weighted by the stablecoin floor; the error
of the correction per stratum with Wilson intervals and its estimate over the 4,090 removed pairs;
the audit agreement and the fallback test (A1.6, A1.7); rater agreement (section 6); the model
reader's agreement (section 9); the R1 extension test (A1.8); all also without seen items.
Stratum F (Amendment 9, A9.5) is analysed separately (`analyse_f`) and enters no figure above.

Inputs (WORK): key.csv, <chain>/mechanical.csv, routes.csv, the returned forms
raters/main_rater<n>/verdicts_rater<n>.csv (see `main_forms`), consensus.csv, model/verdicts_model.csv (optional); for F (optional, all or none): f/key.csv,
f/<chain>/mechanical.csv, the two F forms and f/consensus.csv. Output: results/wp2c.json. Pure functions below; `main` only reads and writes.
`--without-f` analyses the main study while stratum F is still being read (its folders, with blank
forms, exist from A9.4 on, so the all-or-none check would refuse); the result then records
`stratum_F` as not yet read instead of leaving it out silently. Run again without the switch once
both F forms and f/consensus.csv are in.

Failure modes: raises if an item of H lacks Rater 1's verdict, if an item both raters read lacks
a consensus, or if a verdict is not P, N or U.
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
import wp2c_items as I  # noqa: E402
import wp2c_rules as R  # noqa: E402

CATS = R.VERDICTS
BOOT_N, BOOT_SEED = 2_000, 2026112903
Z95 = 1.959963984540054
FALLBACK_RATE = 0.10
WORDING_PRECISION = 0.80        # section 7: below it, "candidate successes"
FALLBACK_DECISION = "not carried out (Amendment 10, 6 Dec 2026)"
REMOVED_SIZES = {"R1": 340, "R2": 3727, "R3": 23}
S_SIZE = 447
# Amendment 4 (A4.2): two dossiers read in full while the build was checked (A3.0); reported
# without them as for the items flagged `seen` when the items were drawn.
SEEN_DURING_BUILD = frozenset({"item_0291", "item_0556"})


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kappa(a: list[str], b: list[str], cats=CATS) -> float | None:
    """Cohen's kappa; None when undefined (no items, or chance agreement of 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def boot_kappa(a: list[str], b: list[str], n: int = BOOT_N, seed: int = BOOT_SEED):
    if not a:
        return None
    rng = np.random.default_rng(seed)
    aa, bb = np.array(a), np.array(b)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        k = kappa(list(aa[i]), list(bb[i]))
        if k is not None:
            vals.append(k)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def agreement(a: list[str], b: list[str]) -> dict:
    n = len(a)
    return {"items": n, "raw": (sum(x == y for x, y in zip(a, b)) / n) if n else None,
            "kappa": kappa(a, b), "kappa_95": boot_kappa(a, b)}


def final_verdicts(key: pd.DataFrame, mech: pd.DataFrame, routes: pd.DataFrame,
                   r1: pd.DataFrame, r2: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    """A1.5: consensus where both read, Rater 1 where only Rater 1 read, the rule elsewhere."""
    cols = {"verdict": "mechanical", "verdict_frozen": "mechanical_frozen"}
    df = key.merge(mech[[c for c in ["item", *cols] if c in mech]].rename(columns=cols), on="item")
    if "mechanical_frozen" not in df:
        df["mechanical_frozen"] = df["mechanical"]
    df = df.merge(routes[["item", "in_h", "rater2", "audit"]], on="item")
    v1 = dict(zip(r1["item"], r1["verdict_given"]))
    v2 = dict(zip(r2["item"], r2["verdict_given"]))
    vc = dict(zip(cons["item"], cons["consensus"]))
    fin, src = [], []
    for it, in_h, both, mv in zip(df["item"], df["in_h"], df["rater2"], df["mechanical"]):
        if not in_h:
            fin.append(mv); src.append("rule")
        elif both:
            if it not in v1 or it not in v2:
                raise ValueError(f"{it}: read by both raters, a verdict is missing")
            if v1[it] == v2[it] and v1[it] in CATS:
                fin.append(v1[it]); src.append("both raters")
            elif it in vc:
                fin.append(vc[it]); src.append("consensus")
            else:
                raise ValueError(f"{it}: read by both raters, no consensus")
        else:
            if it not in v1:
                raise ValueError(f"{it}: in H without Rater 1's verdict")
            fin.append(v1[it]); src.append("rater 1")
    bad = set(fin) - set(CATS)
    if bad:
        raise ValueError(f"verdicts {bad} not in {CATS}")
    df["final"], df["final_source"] = fin, src
    # Amendment 3 (A3.2): the same final verdicts with the frozen Q2/Q4 rule outside H.
    df["final_frozen"] = np.where(df["final_source"] == "rule", df["mechanical_frozen"], df["final"])
    df["rater1"] = df["item"].map(v1)
    df["rater2_v"] = df["item"].map(v2)
    return df


def precision(df: pd.DataFrame, col: str, stratum: str, chains) -> dict:
    """P, N, U of a census stratum; P/(P+N) with bounds P/n and (P+U)/n; floor shares likewise."""
    s = df[df["stratum"] == stratum]
    out = {}
    for name, g in [("all", s)] + [(c, s[s["chain"] == c]) for c in chains]:
        P, N, U = (int((g[col] == x).sum()) for x in CATS)
        n = len(g)
        floor = g["floor_usd"].astype(float)
        fl = float(floor.sum())
        fP = float(floor[g[col] == "P"].sum())
        fU = float(floor[g[col] == "U"].sum())
        out[name] = {"items": n, "P": P, "N": N, "U": U,
                     "precision_point": (P / (P + N)) if P + N else None,
                     "precision_lower": (P / n) if n else None,
                     "precision_upper": ((P + U) / n) if n else None,
                     "floor_usd": round(fl, 2), "floor_P_usd": round(fP, 2),
                     "floor_share_lower": (fP / fl) if fl else None,
                     "floor_share_upper": ((fP + fU) / fl) if fl else None}
    return out


def precision_s(df: pd.DataFrame, col: str = "final") -> dict:
    out = precision(df, col, "S", I.CHAINS)
    out["all"]["paper_wording"] = ("candidate successes" if out["all"]["precision_point"] is not None
                                   and out["all"]["precision_point"] < WORDING_PRECISION else "successes")
    return out


def correction_error(df: pd.DataFrame, col: str = "final") -> dict:
    out, est, lo, hi = {}, 0.0, 0.0, 0.0
    for st, size in REMOVED_SIZES.items():
        g = df[df["stratum"] == st]
        k, n = int((g[col] == "P").sum()), len(g)
        w = wilson(k, n)
        out[st] = {"read": n, "P": k, "size": size, "share": (k / n) if n else None,
                   "wilson_95": list(w), "census": n == size}
        if n:
            est += size * k / n
            lo += size * w[0] if n < size else k
            hi += size * w[1] if n < size else k
    out["estimated_poisoning_among_removed"] = {"point": est, "conservative_95": [lo, hi],
                                                 "removed": sum(REMOVED_SIZES.values())}
    return out


def audit(df: pd.DataFrame) -> dict:
    a = df[df["audit"]]
    mech, human = a["mechanical"].tolist(), a["final"].tolist()
    k = sum(x != y for x, y in zip(mech, human))
    rate = (k / len(a)) if len(a) else None
    p = a[a["mechanical"] == "P"]                # Amendment 10 (A10.2): the audit's bound on mechanical P
    kp = int((p["mechanical"] != p["final"]).sum())
    return {**agreement(mech, human), "differ": k, "differ_rate": rate,
            "differ_wilson_95": list(wilson(k, len(a))),
            "fallback_triggered": rate is not None and rate > FALLBACK_RATE,
            "mechanical_P": {"items": int(len(p)), "differ": kp,
                             "differ_wilson_95": list(wilson(kp, len(p)))},
            # descriptive, beside A10.2: the audited items the rule did not judge P
            "mechanical_not_P": {"items": int(len(a) - len(p)), "differ": k - kp,
                                 "differ_wilson_95": list(wilson(k - kp, len(a) - len(p)))}}


def analyse(key, mech, routes, r1, r2, cons, model=None,
            seen_extra: frozenset = SEEN_DURING_BUILD) -> dict:
    df = final_verdicts(key, mech, routes, r1, r2, cons)
    both = df[df["rater2"]]
    out = {"items": int(len(df)), "final_source": df["final_source"].value_counts().to_dict()}
    flag = lambda c: routes[c].astype(str).str.lower().eq("true")      # noqa: E731
    out["audit_items"] = int(flag("audit").sum())
    if "audit_a1" in routes:                       # Amendment 6, A6.1: the audit was reduced
        out["audit_reduced_a6"] = {"before": int(flag("audit_a1").sum()),
                                   "after": out["audit_items"]}
    seen = df["seen"].astype(bool) | df["item"].isin(seen_extra)
    out["seen_items"] = int(seen.sum())
    for label, sub in (("all", df), ("without_seen", df[~seen])):
        out[label] = {"precision_S": precision_s(sub), "precision_S_mechanical":
                      precision_s(sub, "mechanical"), "correction_error": correction_error(sub),
                      "correction_error_mechanical": correction_error(sub, "mechanical"),   # A1.6
                      "audit": audit(sub),
                      "frozen_native_rule": {   # Amendment 3, A3.2 sensitivity
                          "items_changed": int((sub["mechanical"] != sub["mechanical_frozen"]).sum()),
                          "precision_S": precision_s(sub, "final_frozen"),
                          "precision_S_mechanical": precision_s(sub, "mechanical_frozen"),
                          "correction_error": correction_error(sub, "final_frozen")}}
    out["rater_agreement"] = agreement(both["rater1"].tolist(), both["rater2_v"].tolist())
    for q in ("q1", "q2", "q3", "q4", "q5", "q6"):
        m = r1[["item", q]].merge(r2[["item", q]], on="item", suffixes=("_1", "_2"))
        out["rater_agreement"][f"{q}_raw"] = (float((m[f"{q}_1"] == m[f"{q}_2"]).mean())
                                              if len(m) else None)
    out["rater_verdicts"] = rater_verdicts(r1, r2)
    r1s = df[(df["stratum"] == "R1")]
    out["r1_extension_triggered"] = bool((r1s["final"] == "P").any())
    out["fallback_triggered"] = out["all"]["audit"]["fallback_triggered"]
    if out["fallback_triggered"]:                # Amendment 10: triggered, not carried out
        out["fallback_decision"] = FALLBACK_DECISION
    outside = df[~df["in_h"].astype(str).str.lower().isin(["true", "1"])]
    out["outside_h_mechanical"] = {v: int((outside["mechanical"] == v).sum()) for v in CATS}
    # Amendment 10 (A10.2), descriptive: final verdicts per stratum, split by who gave them (people
    # for items of H, the rule outside H), so that the text can say which counts rest on the rule.
    people = df["final_source"] != "rule"
    out["final_by_stratum_and_source"] = {
        s: {g: {v: int(((df["stratum"] == s) & sel & (df["final"] == v)).sum()) for v in CATS}
            for g, sel in (("people", people), ("rule", ~people))}
        for s in sorted(df["stratum"].unique())}
    if model is not None:
        mv = dict(zip(model["item"], model["verdict_given"]))
        parsed = df[df["item"].isin(mv)]
        out["model_reader"] = {
            "items": int(len(df)), "parsed": int(len(parsed)),
            "never_parsed": int(len(df) - len(parsed)),
            "vs_mechanical": agreement(parsed["item"].map(mv).tolist(),
                                       parsed["mechanical"].tolist()),
            "vs_final": agreement(parsed["item"].map(mv).tolist(), parsed["final"].tolist())}
        for name, col in (("vs_rater1", "rater1"), ("vs_rater2", "rater2_v")):
            g = parsed[parsed[col].notna()]
            out["model_reader"][name] = agreement(g["item"].map(mv).tolist(), g[col].tolist())
    return out


def rater_verdicts(r1: pd.DataFrame, r2: pd.DataFrame) -> dict:
    """Section 6: each rater's own verdicts (before discussion), and section 5: the departures from
    the rule, i.e. items whose given verdict differs from the verdict the rule gives on that rater's
    answers (`verdict_by_rule` of the form). Pure."""
    out = {}
    for name, f in (("rater1", r1), ("rater2", r2)):
        missing = {"verdict_given", "verdict_by_rule"} - set(f.columns)
        if missing:
            raise ValueError(f"{name}: form lacks {sorted(missing)}")
        g = f["verdict_given"].astype(str)
        out[name] = {"items": int(len(f)), **{v: int((g == v).sum()) for v in CATS},
                     "departures": int((g != f["verdict_by_rule"].astype(str)).sum())}
    return out


def final_f(key: pd.DataFrame, mech: pd.DataFrame, f1: pd.DataFrame, f2: pd.DataFrame,
            cons: pd.DataFrame) -> pd.DataFrame:
    """A9.4: both raters read every F item; their verdict where they agree, else the consensus."""
    df = key.merge(mech[["item", "verdict"]].rename(columns={"verdict": "mechanical"}), on="item")
    if len(df) != len(key):
        raise ValueError("F items without a mechanical answer")
    v1 = dict(zip(f1["item"], f1["verdict_given"]))
    v2 = dict(zip(f2["item"], f2["verdict_given"]))
    vc = dict(zip(cons["item"], cons["consensus"]))
    fin = []
    for it in df["item"]:
        if it not in v1 or it not in v2:
            raise ValueError(f"{it}: an F verdict is missing")
        if v1[it] == v2[it] and v1[it] in CATS:
            fin.append(v1[it])
        elif it in vc:
            fin.append(vc[it])
        else:
            raise ValueError(f"{it}: raters differ and there is no consensus")
    if set(fin) - set(CATS):
        raise ValueError(f"verdicts {set(fin) - set(CATS)} not in {CATS}")
    return df.assign(final=fin, rater1=df["item"].map(v1), rater2_v=df["item"].map(v2))


def analyse_f(key, mech, f1, f2, cons, model=None, chains=("arbitrum-one", "optimism")) -> dict:
    """A9.5: stratum F reported on its own, with and without its seen items."""
    df = final_f(key, mech, f1, f2, cons)
    seen = df["seen"].astype(str).str.lower().eq("true")
    out = {"items": int(len(df)), "seen_items": int(seen.sum())}
    for label, sub in (("all", df), ("without_seen", df[~seen])):
        out[label] = {"precision_F": precision(sub, "final", "F", chains),
                      "precision_F_mechanical": precision(sub, "mechanical", "F", chains)}
    out["rater_agreement"] = agreement(df["rater1"].tolist(), df["rater2_v"].tolist())
    out["mechanical_vs_final"] = agreement(df["mechanical"].tolist(), df["final"].tolist())
    mp = df[df["mechanical"] == "P"]
    out["mechanical_P"] = {"items": int(len(mp)), "final_not_P": int((mp["final"] != "P").sum())}
    fl = pd.to_numeric(df["floor_usd"], errors="raise")
    top = df.loc[fl.idxmax()]
    out["largest_floor_item"] = {"floor_usd": float(fl.max()), "final": str(top["final"]),
                                 "seen": bool(str(top["seen"]).lower() == "true")}
    out["rater_verdicts"] = rater_verdicts(f1, f2)
    if model is not None:
        mv = dict(zip(model["item"], model["verdict_given"]))
        parsed = df[df["item"].isin(mv)]
        out["model_reader"] = {"items": int(len(df)), "parsed": int(len(parsed)),
                               "vs_final": agreement(parsed["item"].map(mv).tolist(),
                                                     parsed["final"].tolist())}
    return out


def _f_inputs(W: Path) -> tuple | None:
    """F inputs if every one is present, None if none is; raises on a partial set."""
    F = W / "f"
    need = [F / "key.csv", F / "consensus.csv",
            F / "raters" / "f_rater1" / "f_verdicts_rater1.csv",
            F / "raters" / "f_rater2" / "f_verdicts_rater2.csv"]
    have = [p.exists() for p in need]
    if not any(have):
        return None
    if not all(have):
        raise FileNotFoundError(f"F inputs incomplete: {[str(p) for p, h in zip(need, have) if not h]}")
    mech = pd.concat([pd.read_csv(p, dtype=str) for p in sorted(F.glob("*/mechanical.csv"))])
    return (pd.read_csv(need[0], dtype={"item": str}), mech,
            pd.read_csv(need[2], dtype=str), pd.read_csv(need[3], dtype=str),
            pd.read_csv(need[1], dtype=str))


def main_forms(W: Path) -> list[Path]:
    """The two returned main-study forms, where the web import (and a form returned as a file)
    puts them: WORK/raters/main_rater<n>/verdicts_rater<n>.csv. The files of the same name at the
    top of WORK are the blank forms that wp2c_route wrote and are never read here. Raises if a
    returned form is missing (found by a dry run on synthetic inputs, 4 Dec 2026, before any
    main-study form was returned)."""
    forms = [W / "raters" / f"main_rater{r}" / f"verdicts_rater{r}.csv" for r in (1, 2)]
    missing = [str(f) for f in forms if not f.exists()]
    if missing:
        raise FileNotFoundError(f"returned main-study form missing: {missing}")
    return forms


F_NOT_READ = {"status": "not yet read", "note": "analysed with --without-f, before both F forms and the F consensus were in (A9.4)"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--without-f", action="store_true",
                    help="analyse the main study only; record stratum F as not yet read")
    args = ap.parse_args(argv)
    W = I.WORK
    key = pd.read_csv(W / "key.csv", dtype={"item": str})
    mech = pd.concat([pd.read_csv(W / c / "mechanical.csv", dtype=str) for c in I.CHAINS])
    routes = pd.read_csv(W / "routes.csv", dtype={"item": str})
    f1, f2 = main_forms(W)
    r1 = pd.read_csv(f1, dtype=str)
    r2 = pd.read_csv(f2, dtype=str)
    cons = pd.read_csv(W / "consensus.csv", dtype=str)
    mp = W / "model" / "verdicts_model.csv"
    model = pd.read_csv(mp, dtype=str) if mp.exists() else None
    res = analyse(key, mech, routes, r1, r2, cons, model)
    if args.without_f:
        res["stratum_F"] = dict(F_NOT_READ)
    else:
        f_in = _f_inputs(W)
        if f_in is not None:
            res["stratum_F"] = analyse_f(*f_in, model=model)
    (I.STACK_RESULTS / "wp2c.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("items", "fallback_triggered",
                                          "r1_extension_triggered")}, indent=2))


if __name__ == "__main__":
    main()
