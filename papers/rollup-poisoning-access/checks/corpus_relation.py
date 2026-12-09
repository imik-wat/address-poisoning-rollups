"""Facts about the corpus and registry that relate this paper to the provenance article [32].

Purpose
-------
The description of the shared corpus here differs in places from that of the IEEE Access article
that introduced it. This script records the facts that settle the differences:
- the Parquet bytes under the corpus directory, split into the five rollups and other directories
  (the article summed every Parquet file under the directory, which also holds Ethereum chunks);
- the compression codec of the five rollups' log files;
- the Transfer logs that match neither token standard (`erc20_transfers` minus `transfer_logs` of
  results/wp9_provenance.json, where both are recorded);
- the block and time of the first log of each rollup (whether the history before the Nitro and
  Bedrock upgrades of Arbitrum One and Optimism is in the corpus);
- per chain, the date the registry entries were first committed (git history of
  analysis/config/tokens.json) and the highest Transfer-log rank of a kept token (`data_rank`).

Inputs: CORPUS (main checkout data/raw/hypersync), results/wp9_provenance.json, the git history
and the current analysis/config/tokens.json. Output: results/corpus_relation.json.
Failure modes: raises if a rollup has no chunk, a codec cannot be read, or a registry chain never
appears in the history.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, STACK_RESULTS, WORKTREE  # noqa: E402

ROLLUPS = ("arbitrum-one", "optimism", "base", "zksync-era", "polygon-zkevm")
TOKENS = "analysis/config/tokens.json"
ACCESS_REPORTED = {"corpus_gb": 603, "codec": "Snappy", "residual_rows": 3024,
                   "source": "papers/lure-broadcast/results/systems.json (corpus_bytes_on_disk = "
                             "every *.parquet under data/raw/hypersync), sections/systems.tex"}


def parquet_bytes(root: Path) -> dict:
    """Bytes of *.parquet per top-level directory under root (AppleDouble files skipped)."""
    out = collections.Counter()
    for p in root.rglob("*.parquet"):
        if not p.name.startswith("._"):
            out[p.relative_to(root).parts[0]] += p.stat().st_size
    return dict(out)


def codecs(root: Path, chains=ROLLUPS) -> dict:
    out = collections.Counter()
    for c in chains:
        files = [p for p in (root / c).rglob("logs.parquet") if not p.name.startswith("._")]
        if not files:
            raise FileNotFoundError(f"no chunk of {c} under {root}")
        for p in files:
            out[pq.ParquetFile(p).metadata.row_group(0).column(0).compression] += 1
    return dict(out)


def uncompressed_chunks(root: Path, chains=ROLLUPS) -> dict:
    """Per chain, the chunks whose log file is stored without compression, and whether they are
    the chain's lowest chunks (AppleDouble files skipped)."""
    out = {}
    for c in chains:
        chunks = sorted(p for p in (root / c).glob("chunk_*") if (p / "logs.parquet").exists())
        names = [p.name for p in chunks
                 if pq.ParquetFile(p / "logs.parquet").metadata.row_group(0).column(0).compression
                 == "UNCOMPRESSED"]
        if names:
            out[c] = {"chunks": names, "lowest": names == [p.name for p in chunks[:len(names)]]}
    return out


def first_log(root: Path, chain: str) -> dict:
    """Block and UTC time of the first log of a chain (lowest chunk; AppleDouble files skipped)."""
    chunks = sorted(p for p in (root / chain).glob("chunk_*") if (p / "logs.parquet").exists())
    if not chunks:
        raise FileNotFoundError(f"no chunk of {chain} under {root}")
    t = pq.read_table(chunks[0] / "logs.parquet", columns=["block_number"])
    b = min(int(x) for x in t.column("block_number").to_pylist())
    bl = pq.read_table(chunks[0] / "blocks.parquet", columns=["number", "timestamp"]).to_pydict()
    ts = {int(n, 16) if str(n).startswith("0x") else int(n):
          int(x, 16) if str(x).startswith("0x") else int(x)
          for n, x in zip(bl["number"], bl["timestamp"])}
    if b not in ts:
        raise ValueError(f"{chain}: first log block {b} has no timestamp")
    return {"block": b, "time_utc": dt.datetime.fromtimestamp(ts[b], dt.timezone.utc).isoformat()}


def residual_rows(prov: dict) -> dict:
    """erc20_transfers - transfer_logs per chain where both are recorded."""
    return {c: v["erc20_transfers"] - v["transfer_logs"] for c, v in prov["chains"].items()
            if v.get("transfer_logs") is not None}


def registry_history(lines: list[tuple[str, str, dict]]) -> dict:
    """First commit date per chain from (hash, iso date, tokens.json) oldest first."""
    first = {}
    for h, date, doc in lines:
        for c, entries in doc.get("chains", {}).items():
            if entries and c not in first:
                first[c] = {"commit": h, "date": date[:10]}
    return first


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=WORKTREE, check=True, capture_output=True,
                          text=True).stdout


def main() -> None:
    sizes = parquet_bytes(CORPUS)
    log = _git("log", "--reverse", "--format=%h %aI", "--", TOKENS).split("\n")
    hist = [(h, d, json.loads(_git("show", f"{h}:{TOKENS}")))
            for h, d in (x.split() for x in log if x.strip())]
    first = registry_history(hist)
    cur = json.loads((ANALYSIS / "config" / "tokens.json").read_text())["chains"]
    missing = set(ROLLUPS) - set(first)
    if missing:
        raise ValueError(f"registry chains never committed: {sorted(missing)}")
    prov = json.loads((STACK_RESULTS / "wp9_provenance.json").read_text())
    res = {
        "access_reported": ACCESS_REPORTED,
        "parquet_bytes": {"rollups": sum(sizes.get(c, 0) for c in ROLLUPS),
                          "other_directories": {k: v for k, v in sizes.items() if k not in ROLLUPS},
                          "all": sum(sizes.values())},
        "rollup_log_codecs": codecs(CORPUS),
        "uncompressed_log_chunks": uncompressed_chunks(CORPUS),
        "first_log": {c: first_log(CORPUS, c) for c in ROLLUPS},
        "residual_rows": residual_rows(prov),
        "registry": {c: {"first_committed": first[c]["date"], "commit": first[c]["commit"],
                         "pull_completed": prov["chains"][c]["pull_completed"],
                         "tokens": len(cur[c]),
                         "max_data_rank": max(int(e["data_rank"]) for e in cur[c].values())}
                     for c in ROLLUPS},
        "computed": dt.date.today().isoformat(),
    }
    (STACK_RESULTS / "corpus_relation.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
