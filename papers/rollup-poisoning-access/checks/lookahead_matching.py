"""Look-ahead check of the lookalike matching for payout-confirmed successes (register M1, plan WP2).

Purpose
-------
The detection pipeline matches a lookalike L against the victim V's legitimate counterparties
built over V's FULL history (analysis/src/history.py: "a full-history counterparty set is a
high-recall approximation"). A success can therefore rest on a match against a counterparty C
that V first dealt with only AFTER the poisoning transfer, which a victim could not have been
deceived by. This check measures how many of the confirmed successes are affected.

For every success pair (V, L) of a chain it takes
  * t0: the poisoning timestamp of the pair's first payout (`poison_ts` of the earliest payout row
    in results/<chain>_payouts_direct.csv);
  * the matched counterparties C of (V, L) (results/<chain>_ztt_candidates.csv);
  * the first time V and C exchanged a non-zero transfer of a registry token, in either direction,
    by scanning the corpus (the same definition of "legitimate" that the history uses).
A pair is `time_respecting` if some matched C was first seen strictly before t0, `lookahead_only`
if every matched C was first seen at or after t0, and `no_contact_found` if the scan finds no
contact at all (which would contradict the pipeline and is reported, not hidden).

Inputs (read-only, main checkout): results/<chain>_{payouts_direct,success_pairs_direct,
ztt_candidates}.csv, data/raw/hypersync/<chain>/chunk_*/{logs,blocks}.parquet, and the registry
in analysis/config/tokens.json of this worktree.
Outputs: results/lookahead_<chain>.json (counts) and results/lookahead_<chain>_pairs.csv (one row
per success pair) in this tree.

Complexity: one pass over the chain's logs, reading five columns and filtering on the topic
columns with pyarrow before decoding, so only rows that touch a victim are decoded. Memory is
bounded by one row-group batch per worker.

Failure modes: raises if an input is missing, if a success pair has no payout row or no matched
counterparty, or if the scan reads no chunk. Never drops a pair silently.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, ROOT_RESULTS, STACK_RESULTS  # noqa: E402

sys.path.insert(0, str(ANALYSIS))
from src import registry  # noqa: E402
from paths import corpus_glob  # noqa: E402

ZERO_DATA = "0x" + "0" * 64
ERC20_DATA_HEXLEN = 66
TOPIC_PAD = "0x" + "0" * 24
COLUMNS = ["address", "data", "topic1", "topic2", "block_number"]


# ----------------------------------------------------------------------------- pure logic
def first_payout_t0(payouts: pd.DataFrame) -> pd.DataFrame:
    """Per (victim, lookalike): the poisoning timestamp of the earliest payout.

    Input columns: victim, lookalike, ts, poison_ts. Output columns: victim, lookalike, t0.
    """
    first = payouts.sort_values(["victim", "lookalike", "ts"]).drop_duplicates(
        ["victim", "lookalike"], keep="first")
    return first[["victim", "lookalike", "poison_ts"]].rename(columns={"poison_ts": "t0"}) \
        .reset_index(drop=True)


def unordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def classify(pairs: pd.DataFrame, matched: dict[tuple[str, str], set[str]],
             first_contact: dict[tuple[str, str], int]) -> pd.DataFrame:
    """Classify each success pair by when its matched counterparties were first seen.

    pairs: columns victim, lookalike, t0. matched: (victim, lookalike) -> set of C.
    first_contact: unordered (victim, C) -> earliest timestamp of a legitimate transfer.
    Returns pairs with columns n_matched, earliest_contact, status.
    """
    rows = []
    for v, lk, t0 in pairs[["victim", "lookalike", "t0"]].itertuples(index=False):
        cs = matched.get((v, lk))
        if not cs:
            raise ValueError(f"success pair without a matched counterparty: {v} {lk}")
        times = [first_contact[unordered(v, c)] for c in cs if unordered(v, c) in first_contact]
        earliest = min(times) if times else None
        if earliest is None:
            status = "no_contact_found"
        elif earliest < t0:
            status = "time_respecting"
        else:
            status = "lookahead_only"
        rows.append((v, lk, int(t0), len(cs), earliest, status))
    return pd.DataFrame(rows, columns=["victim", "lookalike", "t0", "n_matched",
                                       "earliest_contact", "status"])


# ----------------------------------------------------------------------------- corpus scan
def _scan_chunk(args) -> dict[tuple[str, str], int]:
    """Earliest legitimate contact per target unordered pair within one chunk."""
    chunk_dir, victims_padded, legit, targets = args
    cd = Path(chunk_dir)
    lp = cd / "logs.parquet"
    out: dict[tuple[str, str], int] = {}
    vpad = pa.array(sorted(victims_padded))
    lset = pa.array(sorted(legit))
    hits = []
    pf = pq.ParquetFile(lp)
    for batch in pf.iter_batches(columns=COLUMNS, batch_size=2_000_000):
        mask = pc.or_(pc.is_in(batch.column("topic1"), value_set=vpad),
                      pc.is_in(batch.column("topic2"), value_set=vpad))
        mask = pc.and_(mask, pc.is_in(batch.column("address"), value_set=lset))
        mask = pc.and_(mask, pc.equal(pc.utf8_length(batch.column("data")), ERC20_DATA_HEXLEN))
        mask = pc.and_(mask, pc.not_equal(batch.column("data"), ZERO_DATA))
        sub = batch.filter(pc.fill_null(mask, False))
        if sub.num_rows:
            hits.append(sub.to_pandas())
    if not hits:
        return out
    df = pd.concat(hits, ignore_index=True)
    blocks = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    ts = blocks["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x))
    bmap = dict(zip(blocks["number"], ts))
    df["s"] = "0x" + df["topic1"].str[-40:]
    df["r"] = "0x" + df["topic2"].str[-40:]
    df["t"] = df["block_number"].map(bmap)
    if df["t"].isna().any():
        raise ValueError(f"{cd}: block without timestamp")
    for s, r, t in df[["s", "r", "t"]].itertuples(index=False):
        k = unordered(s, r)
        if k in targets and (k not in out or t < out[k]):
            out[k] = int(t)
    return out


def scan_first_contact(chain: str, victims: set[str], legit: set[str],
                       targets: set[tuple[str, str]], workers: int) -> dict[tuple[str, str], int]:
    chunks = [c for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain} under {CORPUS}")
    vpad = {TOPIC_PAD + v[2:] for v in victims}
    jobs = [(str(c), vpad, legit, targets) for c in chunks]
    merged: dict[tuple[str, str], int] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(_scan_chunk, jobs), 1):
            for k, t in part.items():
                if k not in merged or t < merged[k]:
                    merged[k] = t
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    return merged


# ----------------------------------------------------------------------------- driver
def matched_counterparties(chain: str, pairs: set[tuple[str, str]]) -> dict:
    path = ROOT_RESULTS / f"{chain}_ztt_candidates.csv"
    out: dict[tuple[str, str], set[str]] = {}
    for part in pd.read_csv(path, usecols=["victim", "lookalike", "matched_counterparty"],
                            chunksize=5_000_000, dtype=str):
        keys = list(zip(part["victim"], part["lookalike"]))
        keep = [k in pairs for k in keys]
        for (v, lk), c in zip([k for k, m in zip(keys, keep) if m],
                              part.loc[keep, "matched_counterparty"]):
            out.setdefault((v, lk), set()).add(c)
    return out


def run(chain: str, workers: int) -> dict:
    succ = pd.read_csv(ROOT_RESULTS / f"{chain}_success_pairs_direct.csv", dtype=str)
    pay = pd.read_csv(ROOT_RESULTS / f"{chain}_payouts_direct.csv",
                      dtype={"victim": str, "lookalike": str})
    t0 = first_payout_t0(pay)
    pairs = succ.merge(t0, on=["victim", "lookalike"], how="left")
    if pairs["t0"].isna().any():
        raise ValueError(f"{chain}: {int(pairs['t0'].isna().sum())} success pairs without payout")
    pairset = set(zip(pairs["victim"], pairs["lookalike"]))
    matched = matched_counterparties(chain, pairset)
    targets = {unordered(v, c) for (v, _), cs in matched.items() for c in cs}
    reg = registry.load_token_registry(chain)
    legit = {"0x" + a for a in reg.legit_addresses}
    first = scan_first_contact(chain, set(pairs["victim"]), legit, targets, workers)
    res = classify(pairs, matched, first)
    STACK_RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(STACK_RESULTS / f"lookahead_{chain}_pairs.csv", index=False)
    counts = res["status"].value_counts().to_dict()
    summary = {
        "chain": chain,
        "success_pairs": int(len(res)),
        "status_counts": {k: int(v) for k, v in sorted(counts.items())},
        "definition": ("time_respecting: some matched counterparty had a non-zero registry-token "
                       "transfer with the victim strictly before the poisoning timestamp of the "
                       "pair's first payout; lookahead_only: every matched counterparty was first "
                       "seen at or after it"),
        "inputs": [f"results/{chain}_success_pairs_direct.csv",
                   f"results/{chain}_payouts_direct.csv",
                   f"results/{chain}_ztt_candidates.csv", f"corpus {chain}",
                   "analysis/config/tokens.json"],
    }
    (STACK_RESULTS / f"lookahead_{chain}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chains", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for chain in a.chains:
        print(json.dumps(run(chain, a.workers)))


if __name__ == "__main__":
    main()
