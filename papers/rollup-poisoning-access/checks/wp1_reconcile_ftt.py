"""Reconciliation with SECRYPT 2026 for counterfeit-token lures (complement of wp1_reconcile.py).

Purpose
-------
SECRYPT 2026 reported 22 payouts after counterfeit-token ("fake") lures on Arbitrum, worth
$174,003, and 5 on Optimism, all confirmed by its manual reading; its largest payout ($82,361)
followed a counterfeit USDC (0xa52cd97c...). Its payout list is not published, so the
reconciliation is made from this paper's side: the counterfeit-token pairs of WP6 whose lure falls
in SECRYPT's window, under D0 (earliest counterfeit row, no condition) and D2, with their payments
and, for the pairs of stratum F, the verdicts of the adjudication. The one payout SECRYPT
identifies by address is matched by its counterfeit contract and amount.

Inputs: WORK/wp6/<chain>/{pairs,logs,fake_rows,contacts,labels}.parquet (checks/wp6_ftt.py), the
F records of WP2c (items, key, mechanical answers, forms, consensus). SECRYPT's figures are quoted
from the submission copy with line numbers; they are data of another paper.
Output: results/wp1_reconcile_ftt.json. Pure functions below; `main` only reads and writes.

Failure modes: raises if a success pair of labels.parquet has no counterfeit rows, if relabelling
a pair does not reproduce its stored class, or if the identified payout is not found exactly once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402
import keymatch as km  # noqa: E402
import pairlogs  # noqa: E402
import wp1_reconcile as W1  # noqa: E402
import wp2c_analyse as A  # noqa: E402
import wp2c_dossier as D  # noqa: E402
import wp2c_f_q2 as Q  # noqa: E402
import wp2c_items as I  # noqa: E402
import wp6_ftt as W6  # noqa: E402

CHAINS = ("arbitrum-one", "optimism")
SHOWCASE_TOKEN = "0xa52cd97c022e5373ee305010ff2263d29bb87a70"   # SECRYPT line 1081
SECRYPT_FAKE = {"source": "submission copy, references/extracted/SECRYPT_2026_73.txt",
                "arbitrum-one": {"poisoning_transfers": 268370, "payouts": 22, "loss_usd": 174003,
                                 "confirmed": 22},
                "optimism": {"poisoning_transfers": 41057, "payouts": 5, "loss_usd": 18236,
                             "note": "the same payouts as its zero-type payouts (lines 927-931)"},
                "largest_payout_usd": 82361, "largest_payout_token": SHOWCASE_TOKEN,
                "lines": "801-805, 927-938, Table 5, 1009-1012, 1024-1081"}


def pair_record(rows, g: pd.DataFrame, cf, self_pair: bool, stable: set, dec: dict) -> dict:
    """D0 and D2 of one pair with lure time, payments in the 30-day window and until PAY_END."""
    out_ts = [int(t) for t in g.loc[g["kind"] == "payout", "ts"]]
    back_ts = [int(t) for t in g.loc[g["kind"] == "return", "ts"]]
    rec = {}
    for lab, r in (("d0", W6.label_one(rows, out_ts, back_ts, None, False, False)),
                   ("d2", W6.label_one(rows, out_ts, back_ts, cf, True, self_pair))):
        x = {"class": r["class"]}
        if r["class"] == "poisoning_success":
            tp = int(r["poison_ts"])
            p = g[g["kind"] == "payout"]
            for k, hi in (("window", tp + W1.WINDOW_S), ("until_pay_end", W1.PAY_END)):
                s = p[(p["ts"] > tp) & (p["ts"] <= hi)]
                x[k] = {"payments": int(len(s)),
                        "stable_usd": float(sum(int(d, 16) / 10 ** dec[t.lower()]
                                                for t, d in zip(s["token"], s["data"])
                                                if t.lower() in stable))}
            x["poison_ts"] = tp
        rec[lab] = x
    return rec


def summarise(recs: pd.DataFrame, lab: str) -> dict:
    s = recs[recs[f"{lab}_class"] == "poisoning_success"]
    w = s[W1.in_window(s[f"{lab}_poison_ts"])]
    out = {"successes_all_time": int(len(s)), "successes_lure_in_window": int(len(w))}
    if lab == "d0":
        out["d2_class_of_these"] = {str(k): int(v) for k, v in w["d2_class"].value_counts().items()}
    for k in ("window", "until_pay_end"):
        out[k] = {"payments": int(w[f"{lab}_{k}_payments"].sum()),
                  "stable_usd": round(float(w[f"{lab}_{k}_stable_usd"].sum()), 2)}
    return out


def chain_records(chain: str) -> pd.DataFrame:
    d = W6._dir(chain)
    lab = pd.read_parquet(d / "labels.parquet")
    succ = lab[(lab["d0"] == "poisoning_success") | (lab["d2"] == "poisoning_success")]
    want = set(zip(succ["v"], succ["r"]))
    logs = pd.read_parquet(d / "logs.parquet")
    ab = pd.MultiIndex.from_arrays([logs["sender"], logs["receiver"]])
    ba = pd.MultiIndex.from_arrays([logs["receiver"], logs["sender"]])
    logs = logs[ab.isin(list(want)) | ba.isin(list(want))]
    fr = pd.read_parquet(d / "fake_rows.parquet")
    ct = pd.read_parquet(d / "contacts.parquet")
    t_other = {(a, b): float(t) for a, b, t in zip(ct["victim"], ct["lookalike"], ct["t_other"])}
    lg = pairlogs.by_pair(logs, want)
    fg = dict(tuple(fr.groupby(["victim", "lookalike", "orientation"])))
    pr = D.load_pricer(chain)
    stable = {t for t, s in pr.symbols.items() if s in D.STABLE_SYMBOLS}
    out = []
    for v, r, o, c0, c2 in succ[["v", "r", "orientation", "d0", "d2"]].itertuples(index=False):
        f = fg.get((v, r, o))
        if f is None:
            raise ValueError(f"{chain}: no counterfeit rows for success pair {(v, r, o)}")
        rows = [(int(t), s == v) for t, s in zip(f["ts"], f["signer"])]
        tf = t_other.get((v, r), float(km.INF))
        rec = pair_record(rows, lg[(v, r)], None if tf >= km.INF else tf, v == r, stable, pr.decimals)
        if (rec["d0"]["class"], rec["d2"]["class"]) != (c0, c2):
            raise ValueError(f"{chain}: relabelling {(v, r, o)} gives {rec['d0']['class']}, "
                             f"{rec['d2']['class']}, stored {c0}, {c2}")
        flat = {"v": v, "r": r, "orientation": o,
                "tokens": ",".join(sorted(set(f["token"].str.lower())))}
        for lab_, x in rec.items():
            flat[f"{lab_}_class"] = x["class"]
            flat[f"{lab_}_poison_ts"] = x.get("poison_ts")
            for k in ("window", "until_pay_end"):
                flat[f"{lab_}_{k}_payments"] = x.get(k, {}).get("payments", 0)
                flat[f"{lab_}_{k}_stable_usd"] = x.get(k, {}).get("stable_usd", 0.0)
        out.append(flat)
    df = pd.DataFrame(out)
    # a pair labelled in both orientations is one pair (as in wp6_ftt's pairs_overlap)
    return df


def f_verdicts() -> pd.DataFrame:
    """Stratum F with the final verdicts as read and the post hoc Q2 recomputation."""
    F = I.WORK / "f"
    items = pd.read_csv(F / "items.csv", dtype=str)
    key = pd.read_csv(F / "key.csv", dtype={"item": str})
    mech = pd.concat([pd.read_csv(p, dtype=str) for p in sorted(F.glob("*/mechanical.csv"))])
    f1 = pd.read_csv(F / "raters" / "f_rater1" / "f_verdicts_rater1.csv", dtype=str)
    f2 = pd.read_csv(F / "raters" / "f_rater2" / "f_verdicts_rater2.csv", dtype=str)
    cons = pd.read_csv(F / "consensus.csv", dtype=str)
    df = Q.recompute(key, mech, f1, f2, cons)
    df = df.merge(mech[["item", "verdict"]].rename(columns={"verdict": "script"}), on="item")
    return df.merge(items[["item", "victim", "lookalike"]], on="item")


def reconcile(recs: dict[str, pd.DataFrame], fv: pd.DataFrame) -> dict:
    res = {"secrypt_reported": SECRYPT_FAKE, "chains": {}}
    fkey = {(v, l): row for v, l, row in zip(fv["victim"], fv["lookalike"], fv.to_dict("records"))}
    for c, df in recs.items():
        one = df.drop_duplicates(["v", "r"])            # orientation does not make a second pair
        x = {"d0": summarise(one, "d0"), "d2": summarise(one, "d2")}
        w = one[(one["d2_class"] == "poisoning_success") & W1.in_window(one["d2_poison_ts"])]
        inf = [fkey[(v, r)] for v, r in zip(w["v"], w["r"]) if (v, r) in fkey]
        x["d2_in_window_in_stratum_F"] = {
            "pairs": len(inf),
            "final": {k: sum(i["final"] == k for i in inf) for k in A.CATS},
            "final_q2_script": {k: sum(i["final_q2_script"] == k for i in inf) for k in A.CATS},
            "stable_usd_window": round(float(sum(
                u for v, r, u in zip(w["v"], w["r"], w["d2_window_stable_usd"]) if (v, r) in fkey)), 2)}
        x["d2_in_window_not_in_stratum_F"] = int(len(w) - len(inf))
        res["chains"][c] = x
    arb = recs["arbitrum-one"]
    hit = arb[arb["tokens"].str.contains(SHOWCASE_TOKEN)].drop_duplicates(["v", "r"])
    hit = hit[hit["d2_window_stable_usd"].round(0) == SECRYPT_FAKE["largest_payout_usd"]]
    if len(hit) != 1:
        raise ValueError(f"SECRYPT's largest payout matched {len(hit)} pairs, expected 1")
    h = hit.iloc[0]
    fi = fkey.get((h["v"], h["r"]))
    res["secrypt_largest_payout"] = {
        "found": True, "counterfeit_token": SHOWCASE_TOKEN,
        "stable_usd_window": round(float(h["d2_window_stable_usd"]), 2),
        "d0": h["d0_class"], "d2": h["d2_class"],
        "lure_in_secrypt_window": bool(W1.in_window([h["d2_poison_ts"]])[0]),
        "in_stratum_F": fi is not None,
        "final": None if fi is None else fi["final"],
        "rater1": None if fi is None else fi["rater1"],
        "rater2": None if fi is None else fi["rater2_v"],
        "script": None if fi is None else fi["script"],
        "final_q2_script": None if fi is None else fi["final_q2_script"],
        "seen": None if fi is None else str(fi["seen"]).lower() == "true"}
    return res


def main() -> None:
    recs = {c: chain_records(c) for c in CHAINS}
    res = reconcile(recs, f_verdicts())
    res["window_utc"] = [pd.Timestamp(W1.WIN_START, unit="s", tz="UTC").isoformat(),
                         pd.Timestamp(W1.WIN_END, unit="s", tz="UTC").isoformat()]
    res["payments_until_utc"] = pd.Timestamp(W1.PAY_END, unit="s", tz="UTC").isoformat()
    (STACK_RESULTS / "wp1_reconcile_ftt.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["chains"], indent=1))
    print(json.dumps(res["secrypt_largest_payout"], indent=1))


if __name__ == "__main__":
    main()
