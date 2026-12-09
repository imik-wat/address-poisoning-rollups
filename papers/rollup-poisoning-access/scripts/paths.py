"""Locations read and written by the code of this package.

  CORPUS        MAIN/data/raw/hypersync          the transfer-log corpus (read only)
  ROOT_RESULTS  MAIN/results                     outputs of the detection pipeline (read only)
  ANALYSIS      analysis/                        the detection pipeline code
  STACK         papers/rollup-poisoning-access   the only place anything is written
  WP2A_WORK     work folder of the candidate stage; WORK, its parent, holds the other work folders
  OTS           the OpenTimestamps client

In this package MAIN is inputs/main and WORK is inputs/work. Override them with
ROLLUPS_MAIN_CHECKOUT, WP2A_WORK and OTS_CLIENT; a relative value is read from the package root.
Importing this module raises if an input directory is missing, so a wrong location fails loudly
instead of yielding empty data.
"""
from __future__ import annotations

import os
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[3]
STACK = WORKTREE / "papers" / "rollup-poisoning-access"
ANALYSIS = WORKTREE / "analysis"


def _local(env: str, default: str) -> Path:
    """The location named by `env`, else `default`; a relative location is read from WORKTREE."""
    p = Path(os.environ.get(env) or default)
    return p if p.is_absolute() else WORKTREE / p


MAIN = _local("ROLLUPS_MAIN_CHECKOUT", "inputs/main")
WP2A_WORK = _local("WP2A_WORK", "inputs/work/wp2a")
WORK = WP2A_WORK.parent
OTS = Path(os.environ.get("OTS_CLIENT") or "ots")
ROOT_RESULTS = MAIN / "results"
CORPUS = MAIN / "data" / "raw" / "hypersync"
STACK_RESULTS = STACK / "results"
GENERATED = STACK / "paper" / "generated"
FIGURES = STACK / "figures"

for _p in (ROOT_RESULTS, ANALYSIS):
    if not _p.is_dir():
        raise FileNotFoundError(f"input directory missing: {_p}")


def corpus_glob(root: Path, chain: str) -> list[Path]:
    """The chunk folders of `chain` under the corpus `root` (normally CORPUS; unsorted, as `glob`
    gives them). Raises if the chain has no chunk, so a stage never scans a missing corpus as an
    empty one. Stages that do not read the corpus (the report stages) run without it."""
    chunks = list((Path(root) / chain).glob("chunk_*"))
    if not chunks:
        raise FileNotFoundError(f"no corpus chunk for {chain} under {root}")
    return chunks
