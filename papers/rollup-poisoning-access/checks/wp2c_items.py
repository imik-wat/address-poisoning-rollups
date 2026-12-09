"""WP2c item lists: strata, samples, pilot and shuffled identifiers (docs/WP2C_PROTOCOL.md 2, 3, A1.11).

Purpose
-------
Draws the items of the adjudication exactly as the protocol fixes them, and nothing else:
  S   D2 success                                                     census
  R1  removed (D0 success, not D2); D0 poison signed by V; a Transfer log between V and L (any
      token, any value, either direction) precedes that poison         sample 60
  R2  removed; D0 poison signed by V; no such log                      sample 40
  R3  removed; D0 poison not signed by V                               census
plus a pilot of 10 seen pairs that are not D2 successes and were not drawn. Samples are allocated
to chains in proportion to the stratum's chain sizes (largest remainder) and drawn with
`default_rng(2026112901)`; identifiers are shuffled with `default_rng(2026112902)`.

Inputs (committed): results/relabel_<chain>_labels.csv, results/signers_<chain>_pairs.csv,
results/victim_logs_<chain>.parquet, results/families_<chain>_sample.md. Outputs (external drive,
A1.11): items.csv, key.csv, pilot.csv, pilot_key.csv in WORK; their SHA-256 in
results/wp2c_manifest.json.

Guards: `draw` refuses unless docs/WP2C_PROTOCOL.md equals the file its proof `.ots` names and
that proof holds a Bitcoin block attestation (the protocol says no item list is drawn before the
anchor), and unless the stratum sizes equal those fixed in the protocol. `sizes` only counts.

Failure modes: raises on a missing input, a pair without a payout log at the label's payout time,
a D0 success without a signer record, or sizes that differ from the protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import OTS, STACK, STACK_RESULTS  # noqa: E402
from paths import WORK as WORK_ROOT  # noqa: E402

CHAINS = ("arbitrum-one", "optimism", "base")
SUCCESS = "poisoning_success"
STRATA = ("S", "R1", "R2", "R3")
SAMPLE = {"R1": 60, "R2": 40}
PILOT_SIZE = 10
SEED_SAMPLE, SEED_SHUFFLE = 2026112901, 2026112902
# Sizes fixed in the protocol (section 2), Arbitrum / Optimism / Base.
FROZEN_SIZES = {"S": (212, 54, 181), "R1": (236, 11, 93), "R2": (1939, 206, 1582),
                "R3": (6, 9, 8)}
# Pairs read by hand before the protocol (section 2), besides the step-2 timelines.
SEEN_BY_HAND = (("arbitrum-one", "0x5a6d0fc05a942a4931c8e62968da5c6c20ce8b4f",
                 "0xc25e68135a16bf2f81407aceddff9d7ef4d997dd"),
                ("base", "0x4ad82a29a469c29f75d74f1e29fb570ad7011aea",
                 "0x191e4555790ed8d94003a87c3a0f4f2d9e153edb"))
PROTOCOL = STACK / "docs" / "WP2C_PROTOCOL.md"
PROOF = STACK / "docs" / "WP2C_PROTOCOL.md.ots"
WORK = WORK_ROOT / "wp2c"
MANIFEST = STACK_RESULTS / "wp2c_manifest.json"
SEEN_LINE = re.compile(r"^V (0x[0-9a-f]{40})\s+L (0x[0-9a-f]{40})\s+t0 ")


# ----------------------------------------------------------------------------- pure logic
def largest_remainder(total: int, sizes: list[int]) -> list[int]:
    """Allocate `total` in proportion to `sizes`; ties of remainders go to the earlier entry."""
    n = sum(sizes)
    if total > n:
        raise ValueError(f"cannot draw {total} from {n}")
    quotas = [total * s / n for s in sizes]
    base = [int(q) for q in quotas]
    order = sorted(range(len(sizes)), key=lambda i: (-(quotas[i] - base[i]), i))
    for i in order[: total - sum(base)]:
        base[i] += 1
    return base


def stratify(lab: pd.DataFrame, signers: pd.DataFrame, earlier: set[tuple[str, str]]) -> pd.Series:
    """Stratum of every D0 success of one chain ('S', 'R1', 'R2', 'R3'); other pairs dropped.

    earlier: pairs (V, L) with a Transfer log between them before the D0 poison.
    """
    if (lab["pipeline_class"] != lab["d0_class"]).any():
        raise ValueError("D0 differs from the pipeline class")
    s = lab[lab["d0_class"] == SUCCESS].merge(
        signers[["victim", "lookalike", "zero_signer"]], on=["victim", "lookalike"], how="left")
    if s["zero_signer"].isna().any():
        raise ValueError(f"{int(s['zero_signer'].isna().sum())} D0 successes without a signer")
    out = []
    for v, lk, d2, zs in zip(s["victim"], s["lookalike"], s["d2_class"], s["zero_signer"]):
        if d2 == SUCCESS:
            out.append("S")
        elif zs != "victim":
            out.append("R3")
        else:
            out.append("R1" if (v, lk) in earlier else "R2")
    return pd.Series(out, index=pd.MultiIndex.from_arrays([s["victim"], s["lookalike"]]))


def earlier_pairs(logs: pd.DataFrame, poison: dict[tuple[str, str], float]) -> set[tuple[str, str]]:
    """Pairs with a Transfer log between V and L (either direction) strictly before the poison."""
    out = set()
    for a, b, t in zip(logs["sender"], logs["receiver"], logs["ts"]):
        for p in ((a, b), (b, a)):
            tp = poison.get(p)
            if tp is not None and t < tp:
                out.add(p)
    return out


def payment_rows(logs: pd.DataFrame, want: dict[tuple[str, str], float]) -> dict:
    """(V, L) -> the earliest payout log (block, log index) at the label's payout time (A1.11)."""
    sub = logs[~logs["is_zero"] & logs["is_registry"]]
    found: dict = {}
    for r in sub.itertuples(index=False):
        t = want.get((r.sender, r.receiver))
        if t is None or r.ts != t:
            continue
        k = (r.sender, r.receiver)
        cur = found.get(k)
        if cur is None or (r.block_number, r.log_index) < (cur["block"], cur["log_index"]):
            found[k] = {"tx_hash": r.tx_hash.lower(), "block": int(r.block_number),
                        "log_index": int(r.log_index), "ts": int(r.ts), "token": r.token.lower(),
                        "value_hex": r.value_hex}
    missing = set(want) - set(found)
    if missing:
        raise ValueError(f"{len(missing)} pairs without a payout log, e.g. {sorted(missing)[:2]}")
    return found


def parse_seen(text: str) -> set[tuple[str, str]]:
    return {(m.group(1), m.group(2)) for m in map(SEEN_LINE.match, text.splitlines()) if m}


def draw(cands: pd.DataFrame, seen: set[tuple[str, str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main items and pilot from the candidate table (chain, victim, lookalike, stratum, ...).

    Returns (main, pilot) with an `item` column. Deterministic given the inputs (A1.11).
    """
    cands = cands.sort_values(["chain", "victim", "lookalike"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED_SAMPLE)
    chosen = [cands[cands["stratum"].isin(["S", "R3"])]]
    for st in ("R1", "R2"):
        pool = cands[cands["stratum"] == st]
        sizes = [int((pool["chain"] == c).sum()) for c in CHAINS]
        for c, k in zip(CHAINS, largest_remainder(SAMPLE[st], sizes)):
            pc = pool[pool["chain"] == c].reset_index(drop=True)
            idx = np.sort(rng.choice(len(pc), size=k, replace=False)) if k else []
            chosen.append(pc.iloc[list(idx)])
    main = pd.concat(chosen, ignore_index=True)
    main["seen"] = [(c, v, lk) in seen for c, v, lk in
                    zip(main["chain"], main["victim"], main["lookalike"])]
    taken = set(zip(main["chain"], main["victim"], main["lookalike"]))
    pool = cands[[(c, v, lk) in seen and (c, v, lk) not in taken and s != "S"
                  for c, v, lk, s in zip(cands["chain"], cands["victim"], cands["lookalike"],
                                         cands["stratum"])]].reset_index(drop=True)
    if len(pool) < PILOT_SIZE:
        raise ValueError(f"only {len(pool)} seen pairs for a pilot of {PILOT_SIZE}")
    pilot = pool.iloc[list(np.sort(rng.choice(len(pool), size=PILOT_SIZE, replace=False)))]
    pilot = pilot.reset_index(drop=True).assign(seen=True)
    pilot["item"] = [f"pilot_{i + 1:02d}" for i in range(len(pilot))]

    order = {s: i for i, s in enumerate(STRATA)}
    main = main.assign(_o=main["stratum"].map(order)).sort_values(
        ["_o", "chain", "victim", "lookalike"]).drop(columns="_o").reset_index(drop=True)
    perm = np.random.default_rng(SEED_SHUFFLE).permutation(len(main))
    main = main.iloc[perm].reset_index(drop=True)
    main["item"] = [f"item_{i + 1:04d}" for i in range(len(main))]
    return main, pilot


# ----------------------------------------------------------------------------- guards
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_anchored(protocol: Path = PROTOCOL, proof: Path = PROOF, ots: Path = OTS) -> str:
    """Raise unless the proof names this file's hash and holds a Bitcoin attestation."""
    info = subprocess.run([str(ots), "info", str(proof)], capture_output=True, text=True,
                          check=True).stdout
    m = re.search(r"File sha256 hash: ([0-9a-f]{64})", info)
    if not m or m.group(1) != sha256(protocol):
        raise RuntimeError(f"{proof.name} is not a proof of the current {protocol.name}")
    if "BitcoinBlockHeaderAttestation" not in info:
        raise RuntimeError(f"{proof.name} is not anchored in a Bitcoin block yet (run ots upgrade)")
    return m.group(1)


def check_sizes(cands: pd.DataFrame) -> dict:
    got = {s: tuple(int(((cands["stratum"] == s) & (cands["chain"] == c)).sum()) for c in CHAINS)
           for s in STRATA}
    if got != FROZEN_SIZES:
        raise ValueError(f"stratum sizes {got} differ from the protocol's {FROZEN_SIZES}")
    return got


# ----------------------------------------------------------------------------- driver
def candidates() -> pd.DataFrame:
    parts = []
    for c in CHAINS:
        lab = pd.read_csv(STACK_RESULTS / f"relabel_{c}_labels.csv",
                          dtype={"victim": str, "lookalike": str})
        sg = pd.read_csv(STACK_RESULTS / f"signers_{c}_pairs.csv", dtype=str)
        logs = pq.read_table(STACK_RESULTS / f"victim_logs_{c}.parquet").to_pandas()
        succ = lab[lab["d0_class"] == SUCCESS]
        poison = {(v, lk): float(t) for v, lk, t in
                  zip(succ["victim"], succ["lookalike"], succ["d0_poison_ts"])}
        st = stratify(lab, sg, earlier_pairs(logs, poison))
        df = succ.set_index(["victim", "lookalike"]).join(st.rename("stratum")).reset_index()
        df["payout_ts"] = np.where(df["stratum"] == "S", df["d2_payout_ts"], df["d0_payout_ts"])
        df["floor_usd"] = np.where(df["stratum"] == "S", df["d2_usd"], df["d0_usd"])
        pay = payment_rows(logs, {(v, lk): float(t) for v, lk, t in
                                  zip(df["victim"], df["lookalike"], df["payout_ts"])})
        for k in ("tx_hash", "block", "log_index", "ts", "token", "value_hex"):
            df[f"payment_{k}"] = [pay[(v, lk)][k] for v, lk in zip(df["victim"], df["lookalike"])]
        df["chain"] = c
        parts.append(df[["chain", "victim", "lookalike", "stratum", "pipeline_class", "d2_class",
                         "floor_usd"] + [f"payment_{k}" for k in
                                         ("tx_hash", "block", "log_index", "ts", "token",
                                          "value_hex")]])
    return pd.concat(parts, ignore_index=True)


def seen_pairs() -> set[tuple[str, str, str]]:
    out = set(SEEN_BY_HAND)
    for c in CHAINS:
        out |= {(c, v, lk) for v, lk in parse_seen(
            (STACK_RESULTS / f"families_{c}_sample.md").read_text())}
    return out


def write_records(main: pd.DataFrame, pilot: pd.DataFrame, work: Path = WORK) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    pub = ["item", "chain", "victim", "lookalike", "payment_tx_hash", "payment_block",
           "payment_log_index", "payment_ts", "payment_token", "payment_value_hex"]
    key = ["item", "stratum", "chain", "pipeline_class", "d2_class", "seen", "floor_usd"]
    files = {"items.csv": main[pub], "key.csv": main[key], "pilot.csv": pilot[pub],
             "pilot_key.csv": pilot[key]}
    digests = {}
    for name, df in files.items():
        p = work / name
        if p.exists():
            raise FileExistsError(f"{p} exists: the items are drawn once")
        df.to_csv(p, index=False)
        digests[name] = sha256(p)
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    man["items"] = {"protocol_sha256": sha256(PROTOCOL), "files": digests,
                    "counts": {s: int((main["stratum"] == s).sum()) for s in STRATA},
                    "pilot": int(len(pilot)), "seen_in_main": int(main["seen"].sum())}
    MANIFEST.write_text(json.dumps(man, indent=2) + "\n")
    return man["items"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["sizes", "draw"])
    a = ap.parse_args()
    if a.stage == "draw":
        h = require_anchored()
        print(f"protocol {h[:12]}... anchored", file=sys.stderr)
    cands = candidates()
    sizes = check_sizes(cands)
    if a.stage == "sizes":
        print(json.dumps(sizes))
        return
    m, p = draw(cands, seen_pairs())
    print(json.dumps(write_records(m, p), indent=2))


if __name__ == "__main__":
    main()
