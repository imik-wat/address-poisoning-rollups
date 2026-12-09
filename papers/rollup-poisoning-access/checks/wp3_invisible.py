"""WP3, second step: compile the classes of poisoning the 4/4 rule cannot see (docs/WP3_INVISIBLE.md).

Purpose: one record of every class outside the recall frame, each with its source file. Computes
nothing new except the share of Transfer logs in registry tokens per chain.

Inputs: results/wp2b_capbound.json, wp2d_window.json, wp4_null.json, wp3_recall.json (optional:
the class is marked pending when absent) of this tree; <chain>_ftt_detection.json,
<chain>_ftt_inbound_detection.json and <chain>_token_volumes.csv of the main checkout; the
registry of this worktree. Output: results/wp3_invisible.json.

Stages: `all` (default) reads the token counts; `scan` writes the two totals per chain to
--totals-dir; `report` reads those totals instead of the token counts. Both give the same bytes.

Failure modes: raises on a missing required input or a token-volume file without a count column.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ROOT_RESULTS, STACK_RESULTS, WORK  # noqa: E402
import success_transactions as st  # noqa: E402

LABEL_CHAINS = ("arbitrum-one", "optimism", "base")
FTT_CHAINS = ("arbitrum-one", "optimism", "base", "zksync-era")
VOLUME_CHAINS = ("arbitrum-one", "optimism", "base", "zksync-era")
TOTALS_DIR = WORK / "wp3_volume_totals"


def _j(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def volume_totals(chain: str) -> dict:
    """Transfer logs in all tokens and in registry tokens, from the per-token counts."""
    legit = {"0x" + a.lower() for a in st.registry.load_token_registry(chain).legit_addresses}
    tot = reg = 0
    for part in pd.read_csv(ROOT_RESULTS / f"{chain}_token_volumes.csv", chunksize=5_000_000,
                            dtype={"token": str}):
        if "count" not in part:
            raise ValueError(f"{chain}: token_volumes without a count column")
        tot += int(part["count"].sum())
        reg += int(part.loc[part["token"].str.lower().isin(legit), "count"].sum())
    return {"transfer_logs": tot, "registry_logs": reg}


def registry_share(chain: str, totals_dir: Path | None = None) -> dict:
    """Share of Transfer logs (all tokens, all values) whose token is in the registry; from the
    per-token counts, or from the totals a `scan` run wrote to `totals_dir`."""
    t = (volume_totals(chain) if totals_dir is None
         else _j(totals_dir / f"{chain}_volume_totals.json"))
    tot, reg = int(t["transfer_logs"]), int(t["registry_logs"])
    return {"transfer_logs": tot, "registry_logs": reg, "registry_share": round(reg / tot, 6)}


def ftt(chain: str) -> dict:
    out = {}
    for name, f in (("outbound", f"{chain}_ftt_detection.json"),
                    ("inbound", f"{chain}_ftt_inbound_detection.json")):
        d = _j(ROOT_RESULTS / f)
        out[name] = {"rows_flagged_4_4": d["poisoning_candidates"],
                     "candidate_rows": d["ftt_transfer_candidates"],
                     "exact_impersonators": d["fake_tokens_exact"]}
    out["note"] = ("whole-history counterparty sets, exact impersonators only, no payout label "
                   "(WP6); inbound rows on Arbitrum include an unresolved lead of a genuine "
                   "router labelled as a lookalike")
    return out


def run(totals_dir: Path | None = None) -> dict:
    cap = _j(STACK_RESULTS / "wp2b_capbound.json")
    win = _j(STACK_RESULTS / "wp2d_window.json")
    wp4 = _j(STACK_RESULTS / "wp4_null.json")
    rec_path = STACK_RESULTS / "wp3_recall.json"
    rec = _j(rec_path) if rec_path.exists() else None
    res = {"note": "docs/WP3_INVISIBLE.md; no class is folded into a recall figure",
           "measured": {}, "not_measured": [
               "dust lures (non-zero registry transfer below $1 from L to V)",
               "lures in tokens outside the registry other than exact impersonators",
               "native-value lures and native-value payments",
               "rows removed by the systemic-address exclusion"]}
    m = res["measured"]
    m["victims_above_cap"] = {"by_chain": cap["chains"], "sensitivity": cap["sensitivity"]}
    m["payments_after_30_days"] = {}
    for c in (*LABEL_CHAINS, "pooled"):
        w = win["labels"]["d2"][c]["windows"]
        m["payments_after_30_days"][c] = {
            "d2_successes_30_days": w["30"]["successes"],
            "d2_successes_end_of_data": w["end"]["successes"],
            "after_30_days": w["end"]["successes"] - w["30"]["successes"],
            "loss_after_30_days_floor_usd": round(w["end"]["loss_F_usd"] - w["30"]["loss_F_usd"], 2)}
    m["crafted_near_misses_levels_2_3"] = {}
    for c in LABEL_CHAINS:
        lv = {x["level"]: x for x in wp4["chains"][c]["levels"]["pairs"]}
        e = {"pairs_level_3": lv[3]["observed_exact"], "pairs_level_2": lv[2]["observed_exact"],
             "level_3_label": lv[3]["label"], "level_2_label": lv[2]["label"]}
        if rec:
            e["outcome_positive_missed"] = rec["chains"][c]["missed_levels_2_3"]
        else:
            e["outcome_positive_missed"] = "pending (results/wp3_recall.json)"
        m["crafted_near_misses_levels_2_3"][c] = e
    m["levels_0_1"] = ({c: rec["chains"][c]["outcome_positive_levels_0_1"] for c in LABEL_CHAINS}
                       if rec else "pending (results/wp3_recall.json)")
    m["fake_token_lures"] = {c: ftt(c) for c in FTT_CHAINS}
    res["context_registry_share_of_transfer_logs"] = {c: registry_share(c, totals_dir)
                                                       for c in VOLUME_CHAINS}
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", nargs="?", choices=["all", "scan", "report"], default="all",
                    help="scan: write the per-chain totals of the token counts to --totals-dir; "
                         "report: read them instead of the token counts")
    ap.add_argument("--totals-dir", default=str(TOTALS_DIR))
    a = ap.parse_args(argv)
    if a.stage == "scan":
        d = Path(a.totals_dir)
        d.mkdir(parents=True, exist_ok=True)
        for c in VOLUME_CHAINS:
            (d / f"{c}_volume_totals.json").write_text(json.dumps(volume_totals(c), indent=1) + "\n")
        return 0
    out = STACK_RESULTS / "wp3_invisible.json"
    out.write_text(json.dumps(run(Path(a.totals_dir) if a.stage == "report" else None),
                              indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
