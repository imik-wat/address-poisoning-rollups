"""Corpus index: the end of each chain's corpus, recorded for the stages that need only that.

Purpose
-------
The report stages of WP2d (payout window) and WP5 (exposure) need one quantity of the corpus: the
time of the last block with a log, per chain. This stage computes it from the corpus with
`wp2d_window.corpus_end_blocks` (which refuses an unfinished chunk, a gap between chunk ranges or
a block outside its chunk) and records it, so that those report stages run without the corpus.

Stages
------
  write   every chain -> results/corpus_index.json
  check   recompute from the corpus and raise on any difference from the record

Inputs: the corpus chunks (main checkout data/raw/hypersync). Output: results/corpus_index.json.
Failure modes: raises where `corpus_end_blocks` raises, on a chain without chunks, and (check)
on any difference. Complexity: one read of each chain's last blocks.parquet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2d_window as wd  # noqa: E402
from paths import corpus_glob  # noqa: E402

CHAINS = ("arbitrum-one", "base", "optimism", "polygon-zkevm", "zksync-era")


def entry(chain: str) -> dict:
    cs = sorted(corpus_glob(wd.D.CORPUS, chain), key=lambda c: int(c.name.split("_")[1]))
    e = wd.corpus_end_blocks(chain)                  # raises on an incomplete corpus
    return {"chunks": len(cs), "last_chunk": cs[-1].name, **e}


def build(chains=CHAINS) -> dict:
    return {"note": "end of each chain's corpus: the last block pulled, the last block with a "
                    "log and its time (Unix seconds); from checks/corpus_index.py",
            "chains": {c: entry(c) for c in chains}}


def write(path: Path | None = None, chains=CHAINS) -> dict:
    path = path or wd.INDEX
    rec = build(chains)
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def check(path: Path | None = None) -> dict:
    path = path or wd.INDEX
    rec = json.loads(path.read_text())
    now = build(tuple(rec["chains"]))
    if now != rec:
        raise ValueError(f"{path.name} differs from the corpus")
    return {"chains": len(rec["chains"]), "equal": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["write", "check"])
    a = ap.parse_args()
    print(json.dumps(write() if a.stage == "write" else check(), indent=1))


if __name__ == "__main__":
    main()
