"""Rows between the two members of a pair, with their kind relative to that pair.

Purpose
-------
The step-4 scanner (`success_transactions._scan_chunk`, `kind_of`) assigns one kind per log: a
non-zero r -> V row is a "payout" of the pair (r, V) when that pair is in the scanned set, and a
"return" of (V, r) only otherwise. When both (V, r) and (r, V) are pairs, grouping by that kind
loses the r -> V rows of (V, r), so a prior r -> V transfer goes unseen and a known counterparty
can be labelled a success (found on 2 Dec 2026: 3 Arbitrum level-0 pairs of WP3; checks/wp2b_label
assigns directions from sender and receiver and is not affected). This module assigns every row to
both directed pairs it belongs to and recomputes the kind relative to each:

  poison_zero  V -> r, zero value      payout  V -> r, non-zero      return  r -> V, non-zero
  (an r -> V zero-value row has no role for (V, r) and is dropped there).

Input: logs with columns sender, receiver, data (+ any others, kept). Output: {(V, r): DataFrame}
for the wanted pairs only. Complexity: linear in the rows; memory about twice the input.
"""
from __future__ import annotations

import pandas as pd

ZERO_DATA = "0x" + "0" * 64


def by_pair(logs: pd.DataFrame, wanted: set[tuple[str, str]]) -> dict[tuple[str, str], pd.DataFrame]:
    if logs.empty or not wanted:
        return {}
    base = logs.drop(columns=[c for c in ("kind", "pv", "pr") if c in logs.columns])
    zero = (base["data"].str.lower() == ZERO_DATA).to_numpy()
    out = base.assign(pv=base["sender"], pr=base["receiver"])
    out["kind"] = ["poison_zero" if z else "payout" for z in zero]
    back = base[~zero].assign(pv=base.loc[~zero, "receiver"], pr=base.loc[~zero, "sender"],
                              kind="return")
    both = pd.concat([out, back], ignore_index=True)
    both = both[pd.MultiIndex.from_arrays([both["pv"], both["pr"]]).isin(wanted)]
    return {k: g.drop(columns=["pv", "pr"]) for k, g in both.groupby(["pv", "pr"], sort=False)}
