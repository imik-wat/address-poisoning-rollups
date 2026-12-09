"""WP7: counterfactual on the D2 successes by display width and by filters (docs/WP7_DESIGN.md).

Purpose
-------
For each of the 447 D2 successes (V, L): every X != L that had a legitimate transfer with V
strictly before the poison, and its (a, b) = matched first and last hex characters with L. A
success is indistinguishable at display (a_d, b_d) if some such X has a >= a_d and b >= b_d.
Filters: whether a lure other than the zero-value one (dust L -> V below $1 after the
time-respecting match and before the first payment; fake-token rows, from WP6 when available)
reached V before the payment.

Stages (WORK/wp7/<chain>/...)
  contacts  corpus scan of the success victims' legitimate transfers (WP3 contact scanner)
  report    results/wp7_counterfactual.json (all chains)

Failure modes: raises on a missing input, a success without its victim's contacts, a success
with no time-respecting X at 4/4 (D2 guarantees one), a WETH day absent from the price snapshot.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import STACK_RESULTS  # noqa: E402
import pairlogs  # noqa: E402
import success_transactions as st  # noqa: E402
import wp2c_dossier as D  # noqa: E402
import wp3_recall as w3  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK.parent / "wp7"
CHAINS = ("arbitrum-one", "optimism", "base")
SYMMETRIC = (4, 5, 6, 7, 8)
# Displays established by the survey (docs/WP7_SURVEY.md): (hex shown after 0x, hex at the end).
SURVEY_DISPLAYS = {
    "MetaMask history (extension and mobile)": (5, 5),
    "Rabby history and send": (6, 6),
    "Rainbow send/confirm; Safe on small screens": (4, 4),
    "Arbiscan / Optimistic Etherscan / Basescan transfer list (server HTML)": (8, 9),
    "ZKsync explorer transfers table": (11, 4),
    "ZKsync explorer transactions table": (5, 4),
    "Blockscout lists": (2, 4),
}
DUST_USD = 1.0


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- pure helpers
def common_prefix(x: str, y: str) -> int:
    """Matched leading hex characters of two 0x-addresses (lower case)."""
    a, b = x[2:].lower(), y[2:].lower()
    n = 0
    while n < 40 and a[n] == b[n]:
        n += 1
    return n


def common_suffix(x: str, y: str) -> int:
    a, b = x[2:].lower()[::-1], y[2:].lower()[::-1]
    n = 0
    while n < 40 and a[n] == b[n]:
        n += 1
    return n


def frontier(ab: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pareto frontier of (a, b) pairs: those no other pair dominates in both."""
    pts = sorted(set(ab), key=lambda p: (-p[0], -p[1]))
    out, best_b = [], -1
    for a, b in pts:
        if b > best_b:
            out.append((a, b))
            best_b = b
    return out


def indistinguishable(front: list[tuple[int, int]], ad: int, bd: int) -> bool:
    return any(a >= ad and b >= bd for a, b in front)


def other_lures(rows: pd.DataFrame, t_match: float, t_pay: float, usd_of) -> dict:
    """Dust rows L -> V (priced below $1) after the time-respecting match and before payment.

    rows: pairlogs rows of (V, L) with kind, ts, token, data.
    """
    ret = rows[(rows["kind"] == "return") & (rows["ts"] > t_match) & (rows["ts"] < t_pay)]
    n = 0
    for tok, d, t in zip(ret["token"], ret["data"], ret["ts"]):
        u = usd_of(tok, d, t)
        if u is not None and u < DUST_USD:
            n += 1
    return {"dust_rows": n}


def make_usd_of(pricer):
    def usd_of(tok, data, ts):
        try:
            return pricer.usd(str(tok).lower(), int(data, 16), int(ts))
        except KeyError as e:
            raise ValueError(f"no price for the day of ts {ts}") from e
    return usd_of


# ----------------------------------------------------------------------------- inputs
def successes(chain: str) -> pd.DataFrame:
    lab = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str)
    s = lab[lab["d2_class"] == "poisoning_success"].copy()
    am = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_anymatch.csv", dtype=str)
    s = s.merge(am[["victim", "lookalike", "first_any_match"]], on=["victim", "lookalike"],
                how="left")
    for c in ("d2_poison_ts", "d2_payout_ts", "first_any_match"):
        s[c] = s[c].astype(float)
    if s["first_any_match"].isna().any():
        raise ValueError(f"{chain}: a D2 success without a time-respecting match time")
    return s.reset_index(drop=True)


def stage_contacts(chain: str, workers: int) -> dict:
    s = successes(chain)
    victims = np.array(sorted({v[2:] for v in s["victim"]}), dtype="S40")
    vf = _dir(chain) / "victims.npy"
    np.save(vf, victims)
    legit = sorted("0x" + a for a in st.registry.load_token_registry(chain).legit_addresses)
    chunks = [str(c) for c in sorted(corpus_glob(st.CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    parts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=w3._c_init,
                             initargs=(str(vf), legit)) as ex:
        for i, part in enumerate(ex.map(w3._c_chunk, chunks), 1):
            parts.append(part)
            print(f"  {chain}: contacts chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["victim", "x"], sort=False)["ts"].min().reset_index()
    df["victim"] = ["0x" + bytes(v).decode() for v in df["victim"]]
    df["x"] = ["0x" + bytes(x).decode() for x in df["x"]]
    df.to_parquet(_dir(chain) / "contacts.parquet", index=False)
    return {"victims": int(len(victims)), "contacts": int(len(df))}


def chain_rows(chain: str) -> list[dict]:
    s = successes(chain)
    ct = pd.read_parquet(_dir(chain) / "contacts.parquet")
    by_v = dict(tuple(ct.groupby("victim")))
    logs = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_logs.csv", dtype={"data": str})
    groups = pairlogs.by_pair(logs, set(zip(s["victim"], s["lookalike"])))
    usd_of = make_usd_of(D.load_pricer(chain))
    out = []
    for r in s.itertuples(index=False):
        c = by_v.get(r.victim)
        if c is None:
            raise ValueError(f"{chain}: no contacts for a success victim")
        prior = c[(c["ts"] < r.d2_poison_ts) & (c["x"] != r.lookalike)]
        ab = [(common_prefix(x, r.lookalike), common_suffix(x, r.lookalike)) for x in prior["x"]]
        fr = frontier(ab)
        if not indistinguishable(fr, 4, 4):
            raise ValueError(f"{chain}: a D2 success without a time-respecting 4/4 match")
        g = groups.get((r.victim, r.lookalike), pd.DataFrame(columns=["kind", "ts", "token",
                                                                      "data"]))
        ol = other_lures(g, r.first_any_match, r.d2_payout_ts, usd_of)
        out.append({"frontier": fr, **ol})
    return out


def report(chains=CHAINS) -> dict:
    res = {"design": "docs/WP7_DESIGN.md", "cost_model": {
        "draws_for_a_b_match": "16^(a+b)",
        "relative_to_4_4": {f"{k}/{k}": 16 ** (2 * (k - 4)) for k in SYMMETRIC}},
        "chains": {}}
    allrows = []
    for c in chains:
        rows = chain_rows(c)
        allrows += rows
        res["chains"][c] = summarise(rows)
    res["pooled"] = summarise(allrows)
    res["pooled"]["note"] = "sum over the three chains, not over independent actors"
    wp6 = STACK_RESULTS / "wp6_ftt.json"
    res["fake_token_lures"] = ("pending: WP6 has not run" if not wp6.exists() else
                               "to be joined from WP6 fake rows")
    return res


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    sym = {f"{k}/{k}": sum(indistinguishable(r["frontier"], k, k) for r in rows)
           for k in SYMMETRIC}
    grid = {}
    for a in range(4, 9):
        for b in range(4, 9):
            grid[f"{a}/{b}"] = sum(indistinguishable(r["frontier"], a, b) for r in rows)
    surveyed = {name: {"display": f"{a}/{b}",
                       "indistinguishable": sum(indistinguishable(r["frontier"], a, b)
                                                for r in rows)}
                for name, (a, b) in SURVEY_DISPLAYS.items()}
    dust = sum(r["dust_rows"] > 0 for r in rows)
    return {"successes": n, "indistinguishable_symmetric": sym,
            "indistinguishable_grid_a_b": grid, "surveyed_displays": surveyed,
            "zero_value_filter": {"also_reached_by_dust": dust,
                                  "only_zero_value_lure_before_payment_excluding_fake_tokens":
                                      n - dust}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["contacts", "report"])
    ap.add_argument("chains", nargs="*", default=list(CHAINS))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    if a.stage == "report":
        (STACK_RESULTS / "wp7_counterfactual.json").write_text(
            json.dumps(report(tuple(a.chains)), indent=1) + "\n")
        print("wrote results/wp7_counterfactual.json")
        return 0
    for c in a.chains:
        r = stage_contacts(c, a.workers)
        print(f"{c} contacts: {json.dumps(r)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
