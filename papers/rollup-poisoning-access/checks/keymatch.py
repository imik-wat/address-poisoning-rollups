"""First contact of a victim with ANY address of a given 4/4 display key (plan WP2a, step 4).

Purpose
-------
The detector flags a zero-value V->L transfer if SOME counterparty X != L of V shares L's first
four and last four hex characters (analysis/src/detect.py, _check_victim at K = 4), but it
records only the best-scoring X. A time-respecting version of that rule must ask whether any
such X was a counterparty of V before the transfer, not only the recorded one. This module
finds, for every target (victim, display key), the two earliest distinct addresses X of that key
that had a legitimate transfer with V, with their times; "other than L" is then exact: use the
first unless it is L, else the second.

Legitimate transfer, as in detect._p2_work: a log of a registry token whose data is not the
zero word, in either direction, the counterparty not systemic (detect._excluded: the zero
address or at least EXCLUDE_LEADING_ZEROS leading zero nibbles).

Representation: victims are indices into a sorted unique 'S40' array (lower-case hex without
0x); a display key is the 32-bit integer of the 8 hex characters (first 4 + last 4); a target
is the exact uint64 (victim index << 32) | key. No hashing.

Failure modes: raises on a log block without a timestamp or a chain without completed chunks.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import CORPUS  # noqa: E402
from paths import corpus_glob  # noqa: E402

ZERO_DATA = "0x" + "0" * 64
TOPIC_PAD = "0x" + "0" * 24
EXCLUDE_LEADING_ZEROS = int(os.environ.get("DETECT_LEADING_ZEROS", 6))  # detect.py default
INF = np.iinfo(np.int64).max

_NIB = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate(b"0123456789abcdef"):
    _NIB[_c] = _i


def _bytes(a: np.ndarray) -> np.ndarray:
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=np.uint8).reshape(-1, 40)


def key32(addrs: np.ndarray) -> np.ndarray:
    """'S40' lower-case hex -> uint32 of first 4 and last 4 hex characters."""
    if len(addrs) == 0:
        return np.zeros(0, dtype=np.uint32)
    b = _NIB[_bytes(addrs)]
    if (b == 255).any():
        raise ValueError("non-hex character in an address")
    cols = np.concatenate([b[:, :4], b[:, 36:]], axis=1).astype(np.uint32)
    out = np.zeros(len(addrs), dtype=np.uint32)
    for j in range(8):
        out = (out << np.uint32(4)) | cols[:, j]
    return out


def systemic(addrs: np.ndarray, leading_zeros: int = EXCLUDE_LEADING_ZEROS) -> np.ndarray:
    """detect._excluded: zero address or >= leading_zeros leading '0' nibbles."""
    if len(addrs) == 0:
        return np.zeros(0, dtype=bool)
    b = _bytes(addrs)[:, :leading_zeros]
    return (b == ord("0")).all(axis=1)


def target(victim_idx: np.ndarray, key: np.ndarray) -> np.ndarray:
    return (victim_idx.astype(np.uint64) << np.uint64(32)) | key.astype(np.uint64)


def two_earliest(tk: np.ndarray, x: np.ndarray, ts: np.ndarray) -> pd.DataFrame:
    """Per target: the two earliest DISTINCT addresses with their first times."""
    df = pd.DataFrame({"tk": tk, "x": x, "ts": ts})
    df = df.groupby(["tk", "x"], sort=False)["ts"].min().reset_index()
    df = df.sort_values(["tk", "ts", "x"], kind="stable")
    df["rank"] = df.groupby("tk").cumcount()
    a = df[df["rank"] == 0].set_index("tk")[["x", "ts"]].rename(columns={"x": "x1", "ts": "t1"})
    b = df[df["rank"] == 1].set_index("tk")[["x", "ts"]].rename(columns={"x": "x2", "ts": "t2"})
    return a.join(b, how="left").reset_index()


def first_other_than(l_addr: np.ndarray, x1: np.ndarray, t1: np.ndarray, x2: np.ndarray,
                     t2: np.ndarray) -> np.ndarray:
    """Earliest time of a matching address other than L (INF if none)."""
    def as_int(t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        miss = np.isnan(t)
        out = np.where(miss, 0, t).astype(np.int64)
        out[miss] = INF
        return out
    t1, t2 = as_int(t1), as_int(t2)
    return np.where(np.asarray(x1) != np.asarray(l_addr), t1, t2)


# ----------------------------------------------------------------------------- corpus scan
_W: dict = {}


def _init(victims_file: str, targets_file: str, legit: list[str]):
    _W["victims"] = np.load(victims_file, mmap_mode="r")
    _W["targets"] = np.load(targets_file, mmap_mode="r")
    _W["vpad"] = pa.array([TOPIC_PAD + a.decode() for a in np.asarray(_W["victims"])])
    _W["legit"] = pa.array(sorted(legit))
    pa.set_cpu_count(1)


def _addr(col) -> np.ndarray:
    s = pc.utf8_lower(pc.utf8_slice_codeunits(col, 26, 66))
    return np.asarray(s.to_numpy(zero_copy_only=False)).astype("S40")


def _side(vic: np.ndarray, other: np.ndarray, victims: np.ndarray, targets: np.ndarray):
    pos = np.minimum(np.searchsorted(victims, vic), len(victims) - 1)
    is_v = victims[pos] == vic
    ok = is_v & ~systemic(other)
    if not ok.any():
        return np.zeros(len(vic), dtype=bool), None
    tk = np.zeros(len(vic), dtype=np.uint64)
    tk[ok] = target(pos[ok], key32(other[ok]))
    tp = np.minimum(np.searchsorted(targets, tk), len(targets) - 1)
    hit = ok & (targets[tp] == tk)
    return hit, tk


def scan_chunk(chunk_dir: str):
    cd = Path(chunk_dir)
    victims, targets = np.asarray(_W["victims"]), _W["targets"]
    bl = pq.read_table(cd / "blocks.parquet", columns=["number", "timestamp"]).to_pandas()
    bnum = bl["number"].astype("uint64").to_numpy()
    bts = bl["timestamp"].map(lambda x: int(x, 16) if str(x).startswith("0x") else int(x)) \
        .astype("int64").to_numpy()
    order = np.argsort(bnum)
    bnum, bts = bnum[order], bts[order]
    TK, X, T = [], [], []
    pf = pq.ParquetFile(cd / "logs.parquet")
    for b in pf.iter_batches(columns=["address", "data", "topic1", "topic2", "block_number"],
                             batch_size=2_000_000):
        m = pc.or_(pc.is_in(b.column("topic1"), value_set=_W["vpad"]),
                   pc.is_in(b.column("topic2"), value_set=_W["vpad"]))
        m = pc.and_(m, pc.is_in(b.column("address"), value_set=_W["legit"]))
        m = pc.and_(m, pc.not_equal(b.column("data"), ZERO_DATA))
        sub = b.filter(pc.fill_null(m, False))
        if not sub.num_rows:
            continue
        s, r = _addr(sub.column("topic1")), _addr(sub.column("topic2"))
        blk = sub.column("block_number").to_numpy().astype(np.uint64)
        pos = np.minimum(np.searchsorted(bnum, blk), len(bnum) - 1)
        if (bnum[pos] != blk).any():
            raise ValueError(f"{cd}: log block without a timestamp")
        ts = bts[pos]
        for vic, oth in ((s, r), (r, s)):
            hit, tk = _side(vic, oth, victims, targets)
            if hit.any():
                TK.append(tk[hit]); X.append(oth[hit]); T.append(ts[hit])
    if not TK:
        return pd.DataFrame(columns=["tk", "x", "ts"])
    df = pd.DataFrame({"tk": np.concatenate(TK), "x": np.concatenate(X), "ts": np.concatenate(T)})
    return df.groupby(["tk", "x"], sort=False)["ts"].min().reset_index()


def scan(chain: str, victims: np.ndarray, targets: np.ndarray, legit: list[str],
         work: Path, workers: int, tag: str) -> pd.DataFrame:
    """victims: sorted unique 'S40'; targets: sorted unique uint64. Returns tk, x1, t1, x2, t2."""
    work.mkdir(parents=True, exist_ok=True)
    vf, tf = work / f"{tag}_victims.npy", work / f"{tag}_targets.npy"
    np.save(vf, victims)
    np.save(tf, targets)
    chunks = [str(c) for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    if not chunks:
        raise FileNotFoundError(f"no completed chunk for {chain} under {CORPUS}")
    parts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(str(vf), str(tf), legit)) as ex:
        for i, part in enumerate(ex.map(scan_chunk, chunks), 1):
            parts.append(part)
            print(f"  {chain}: chunk {i}/{len(chunks)} ({tag})", file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        return pd.DataFrame(columns=["tk", "x1", "t1", "x2", "t2"])
    return two_earliest(df["tk"].to_numpy(np.uint64), df["x"].to_numpy(), df["ts"].to_numpy())
