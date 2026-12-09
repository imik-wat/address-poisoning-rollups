"""WP1, first step: reconciliation with SECRYPT 2026 (docs/WP1_DESIGN.md).

Purpose: put this paper's D2 successes in SECRYPT 2026's window against its reported zero-type
payouts, and characterise the ZKsync candidates that SECRYPT reported as Sybil-like.

Inputs: results/relabel_<chain>_labels.csv and _logs.csv (step 4), the registry and price snapshot
(through wp2d_losses), and of the main checkout zksync-era_ztt_candidates.csv and
zksync-era_attack_transfers.csv. SECRYPT's figures are quoted from the submission copy with line
numbers (docs/WP1_DESIGN.md); they are data of another paper, not measurements of this one.
Output: results/wp1_reconcile.json.

Failure modes: raises on a missing input or a ZKsync candidate pair without zero-value rows.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
import pairlogs  # noqa: E402
import wp2c_dossier as D  # noqa: E402
import wp2d_losses as L  # noqa: E402
from wp7_counterfactual import common_prefix, common_suffix  # noqa: E402

CHAINS = ("arbitrum-one", "optimism")           # SECRYPT's chains with attacks
UTC = dt.timezone.utc
WIN_START = int(dt.datetime(2023, 2, 14, tzinfo=UTC).timestamp())
WIN_END = int(dt.datetime(2024, 3, 25, tzinfo=UTC).timestamp()) - 1   # end of 24 Mar 2024
PAY_END = int(dt.datetime(2025, 1, 1, tzinfo=UTC).timestamp())
WINDOW_S = 30 * 86_400
SECRYPT = {"source": "submission copy, references/extracted/SECRYPT_2026_73.txt",
           "window": "2023-02-14 to 2024-03-24 (lines 264-270)",
           "registry_tokens": {"arbitrum-one": 104, "optimism": 150, "zksync-era": 70,
                               "lines": "349-351"},
           "zero_type": {"arbitrum-one": {"poisoning_transfers": 66359, "payouts": 7,
                                          "loss_non_utility_usd": 2546,
                                          "loss_possible_utility_usd": 36836},
                         "optimism": {"poisoning_transfers": 29160, "payouts": 5,
                                      "loss_non_utility_usd": 18236},
                         "lines": "815-819, Table 5"},
           "zksync_sybil_like": {"transfers": 91, "lines": "646-653"},
           "fake_contracts": {"arbitrum-one": 70, "optimism": 32, "lines": "Table 3"},
           "evaluation": {"arbitrum_zero_type_false_positive": 5, "confirmed": 2,
                          "lines": "1003-1019"}}


def in_window(ts) -> np.ndarray:
    t = np.asarray(ts, dtype=float)
    return (t >= WIN_START) & (t <= WIN_END)


def success_until(rows: pd.DataFrame, tp: int, end: int) -> tuple[bool, float]:
    """Success (any non-zero V -> L payment in (tp, end]) and its stablecoin floor."""
    p = rows[(rows["kind"] == "payout") & (rows["ts"] > tp) & (rows["ts"] <= end)]
    return (len(p) > 0, float(p["usd_F"].sum()) if len(p) else 0.0)


def chain_block(chain: str) -> dict:
    lab = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    logs = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_logs.csv", dtype=str)
    logs["ts"] = logs["ts"].astype(np.int64)
    logs = L.value_logs(logs, D.load_pricer(chain))
    s = lab[lab["d2_class"].isin(["poisoning_success", "poisoning_attempt"])].copy()
    s["tp"] = s["d2_poison_ts"].astype(float)
    s = s[in_window(s["tp"])]
    groups = pairlogs.by_pair(logs, set(zip(s["victim"], s["lookalike"])))
    out = {"attempt_or_success_pairs_with_a_later_payment_poisoned_in_window": int(len(s))}
    for name, end_of in (("label_window_30_days", lambda tp: tp + WINDOW_S),
                         ("payments_until_2025_01_01", lambda tp: PAY_END)):
        n, usd = 0, 0.0
        for v, l_, tp in zip(s["victim"], s["lookalike"], s["tp"]):
            g = groups.get((v, l_))
            if g is None:
                continue
            ok, u = success_until(g, int(tp), int(end_of(tp)))
            n += ok
            usd += u if ok else 0.0
        out[name] = {"successes": int(n), "floor_usd": round(usd, 2)}
    return out


def zksync_block() -> dict:
    c = pd.read_csv(ROOT_RESULTS / "zksync-era_ztt_candidates.csv", dtype=str)
    at = pd.read_csv(ROOT_RESULTS / "zksync-era_attack_transfers.csv",
                     usecols=["sender", "receiver", "is_zero", "ts"], dtype={"sender": str,
                                                                            "receiver": str})
    at["is_zero"] = at["is_zero"].astype(str).str.lower().isin(["true", "1"])
    z = at[at["is_zero"]].groupby(["sender", "receiver"])["ts"].agg(["min", "max", "size"])
    pairs = c[["victim", "lookalike"]].drop_duplicates()
    rows = []
    for v, l_ in pairs.itertuples(index=False):
        if (v, l_) not in z.index:
            raise ValueError("a ZKsync candidate pair without zero-value rows")
        zz = z.loc[(v, l_)]
        rows.append({"vl_prefix": common_prefix(v, l_), "vl_suffix": common_suffix(v, l_),
                     "first_in_window": bool(in_window([zz["min"]])[0])})
    df = pd.DataFrame(rows)
    sim = np.minimum(df["vl_prefix"], df["vl_suffix"])
    return {"candidate_logs": int(len(c)), "pairs": int(len(pairs)),
            "pairs_first_zero_in_secrypt_window": int(df["first_in_window"].sum()),
            "victim_lookalike_similarity_min_prefix_suffix": {
                str(k): int(v) for k, v in sim.value_counts().sort_index().items()},
            "pairs_victim_lookalike_at_least_4_4": int((sim >= 4).sum())}


def run() -> dict:
    return {"design": "docs/WP1_DESIGN.md", "secrypt_reported": SECRYPT,
            "window_utc": [dt.datetime.fromtimestamp(WIN_START, UTC).isoformat(),
                           dt.datetime.fromtimestamp(WIN_END, UTC).isoformat()],
            "payments_until_utc": dt.datetime.fromtimestamp(PAY_END, UTC).isoformat(),
            "d2_in_secrypt_window": {c: chain_block(c) for c in CHAINS},
            "zksync": zksync_block()}


def main() -> int:
    (STACK_RESULTS / "wp1_reconcile.json").write_text(json.dumps(run(), indent=1) + "\n")
    print("wrote results/wp1_reconcile.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
