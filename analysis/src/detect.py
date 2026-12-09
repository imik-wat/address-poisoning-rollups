"""Streaming address-poisoning detection over pulled data (multiprocess, zkSync-scale).

Design goals learned the hard way: (1) use the cores — chunk files fan out across a process
pool; (2) bounded memory — workers stream row-group batches (never a whole ~15 GB chunk),
and victims are processed in bounded batches END-TO-END (build history for a batch, check it,
free it) so nothing accumulates across the whole chain; (3) suppress the false positives that
dominate a naive run — systemic zero/leading-zero addresses (burns, precompiles, vanity-zero)
and high-degree "utility" addresses (per the prior IEEE Access paper's utility exclusion).

Passes per victim batch:
  1. ZTT candidates — zero-value transfers of a VERIFIED-legit token (registry).
  2. Victim-scoped legitimate-counterparty history (counterparties capped -> utility drop).
Then flag a candidate if the receiver is a prefix/suffix lookalike of a real counterparty.

Scope: ZTT only. FTT (fake-token) needs name/symbol metadata for non-legit contracts.
"""
from __future__ import annotations

import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from .dataio import ZERO_DATA, chunk_dirs
from .heuristic import ADDRESS_HEX_LEN, ZERO_ADDRESS, LookalikeThresholds, address_similarity

DEFAULT_WORKERS = 4          # memory-safe cap (zkSync chunks are ~15 GB, scanned concurrently)
BATCH_ROWS = 250_000         # per-worker scan batch -> bounded peak memory
VICTIM_CAP = 150_000         # victims processed per end-to-end round -> bounds memory
MAX_LEVEL = 8                # histogram tracks best-match level 0..8 (free similarity sweep)
# Sensitivity knobs — env-overridable so a sweep runs distinct processes without plumbing.
UTILITY_CAP = int(os.environ.get("DETECT_UTILITY_CAP", 256))          # >this cp => utility, excluded
EXCLUDE_LEADING_ZEROS = int(os.environ.get("DETECT_LEADING_ZEROS", 6))  # systemic addr leading zeros


def default_workers(n_chunks: int) -> int:
    return max(1, min(n_chunks, DEFAULT_WORKERS))


def _excluded(addr: str) -> bool:
    """Systemic address: the zero address, or >= EXCLUDE_LEADING_ZEROS leading zero nibbles
    (burns, precompiles, vanity-zero) — these cause trivial '0000…' prefix false matches."""
    if addr == ZERO_ADDRESS:
        return True
    body = addr[2:]
    z = 0
    for c in body:
        if c != "0":
            break
        z += 1
    return z >= EXCLUDE_LEADING_ZEROS


@dataclass
class DetectionResult:
    chain: str
    total_erc20: int = 0
    ztt_candidates: int = 0
    victims: int = 0
    utility_victims_excluded: int = 0
    poisoning: list[dict] = field(default_factory=list)
    level_hist: dict[int, int] = field(default_factory=dict)


def _completed_logs(chain_dir) -> list[str]:
    return [str(cd / "logs.parquet") for cd in chunk_dirs(chain_dir)
            if (cd / "logs.parquet").exists() and (cd / "_DONE").exists()]


# --- pass 1 workers (ZTT candidates) ---
_P1_LEGIT_ARR = None


def _p1_init(legit):
    global _P1_LEGIT_ARR
    import pyarrow as pa
    _P1_LEGIT_ARR = pa.array(legit)
    pa.set_cpu_count(1)


def _p1_work(lp: str):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(lp)
    total, recs = 0, []
    cols = ["address", "data", "topic1", "topic2", "transaction_hash", "log_index"]
    for b in pf.iter_batches(batch_size=BATCH_ROWS, columns=cols):
        data = b.column("data")
        total += pc.sum(pc.not_equal(data, "0x")).as_py() or 0  # ERC-20 count
        sub = b.filter(pc.and_(pc.equal(data, ZERO_DATA),
                               pc.is_in(b.column("address"), value_set=_P1_LEGIT_ARR)))
        if not sub.num_rows:
            continue
        t1 = sub.column("topic1").to_pylist()
        t2 = sub.column("topic2").to_pylist()
        addr = sub.column("address").to_pylist()
        txh = sub.column("transaction_hash").to_pylist()
        li = sub.column("log_index").to_pylist()
        for i in range(sub.num_rows):
            s = "0x" + t1[i][-ADDRESS_HEX_LEN:]
            r = "0x" + t2[i][-ADDRESS_HEX_LEN:]
            if _excluded(s) or _excluded(r):     # drop systemic sender/receiver
                continue
            recs.append((s, r, addr[i].lower(), txh[i], li[i]))
    return total, recs


# --- pass 2 workers (counterparty history for a victim batch) ---
_P2_LEGIT_ARR = None
_P2_VSET: set[str] = set()
_P2_VTOPIC_ARR = None


def _p2_init(legit, victims, victim_topics):
    global _P2_LEGIT_ARR, _P2_VSET, _P2_VTOPIC_ARR
    import pyarrow as pa
    _P2_LEGIT_ARR = pa.array(legit)
    _P2_VSET = set(victims)
    _P2_VTOPIC_ARR = pa.array(victim_topics)
    pa.set_cpu_count(1)


def _p2_work(lp: str):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(lp)
    hist: dict[str, set[str]] = defaultdict(set)
    for b in pf.iter_batches(batch_size=BATCH_ROWS, columns=["address", "data", "topic1", "topic2"]):
        touches = pc.or_(pc.is_in(b.column("topic1"), value_set=_P2_VTOPIC_ARR),
                         pc.is_in(b.column("topic2"), value_set=_P2_VTOPIC_ARR))
        sub = b.filter(pc.and_(pc.and_(
            pc.is_in(b.column("address"), value_set=_P2_LEGIT_ARR),
            pc.not_equal(b.column("data"), ZERO_DATA)), touches))
        if not sub.num_rows:
            continue
        t1 = sub.column("topic1").to_pylist()
        t2 = sub.column("topic2").to_pylist()
        for i in range(sub.num_rows):
            a = "0x" + t1[i][-ADDRESS_HEX_LEN:]
            bb = "0x" + t2[i][-ADDRESS_HEX_LEN:]
            if a in _P2_VSET and not _excluded(bb) and len(hist[a]) <= UTILITY_CAP:
                hist[a].add(bb)
            if bb in _P2_VSET and not _excluded(a) and len(hist[bb]) <= UTILITY_CAP:
                hist[bb].add(a)
    return {k: v for k, v in hist.items()}


def _build_history_batch(logs, legit, victim_batch, nw):
    """Merge per-chunk partial histories for one victim batch; mark utility victims (None)."""
    pad = "0x" + "0" * (64 - ADDRESS_HEX_LEN)
    vtopics = [pad + v[2:] for v in victim_batch]
    hist: dict[str, set[str] | None] = {}
    with ProcessPoolExecutor(max_workers=nw, initializer=_p2_init,
                             initargs=(legit, victim_batch, vtopics)) as ex:
        for partial in ex.map(_p2_work, logs):
            for v, cps in partial.items():
                cur = hist.get(v, set())
                if cur is None:
                    continue
                cur.update(cps)
                hist[v] = None if len(cur) > UTILITY_CAP else cur
    return hist


def _check_victim(cands, cps, thresholds, chain, transfer_type="zero"):
    """Bucket-index a victim's counterparties; classify each candidate. Records the full
    best-match level (0..MAX_LEVEL) so similarity-threshold sensitivity is free; flags at
    the configured K. Returns (poison_records, level_counts)."""
    K = max(thresholds.min_prefix, thresholds.min_suffix)
    topK: dict[tuple, list[str]] = defaultdict(list)          # cp list at level K (for records)
    counts = [defaultdict(int) for _ in range(MAX_LEVEL)]     # counts[k-1] = (first_k,last_k) freq
    for cp in cps:
        a = cp[2:]
        topK[(a[:K], a[-K:])].append(cp)
        for k in range(1, MAX_LEVEL + 1):
            counts[k - 1][(a[:k], a[-k:])] += 1
    poison, levels = [], defaultdict(int)
    for r, token, txh, li in cands:
        a = r[2:]
        self_in = r in cps
        best = 0
        for k in range(MAX_LEVEL, 0, -1):
            if counts[k - 1].get((a[:k], a[-k:]), 0) - (1 if self_in else 0) > 0:
                best = k
                break
        levels[best] += 1
        if best >= K:
            matches = [cp for cp in topK.get((a[:K], a[-K:]), ()) if cp != r]
            bcp = max(matches, key=lambda cp: address_similarity(r, cp).score())
            sim = address_similarity(r, bcp)
            poison.append({"chain": chain, "tx_hash": txh, "log_index": int(li),
                           "transfer_type": transfer_type, "lookalike": r, "token": token,
                           "matched_counterparty": bcp,
                           "sim_prefix": sim.prefix_len, "sim_suffix": sim.suffix_len})
    return poison, levels


def _label(res, cand_by_victim, logs, legit, thresholds, nw, chain, transfer_type):
    """Shared: victim-scoped history (bounded batches) + lookalike check for candidates."""
    victims = list(cand_by_victim)
    levels: dict[int, int] = defaultdict(int)
    for i in range(0, len(victims), VICTIM_CAP):
        vb = victims[i:i + VICTIM_CAP]
        hist = _build_history_batch(logs, legit, vb, nw)
        for v in vb:
            cps = hist.get(v)
            cands = cand_by_victim[v]
            if cps is None:                       # utility victim -> excluded
                res.utility_victims_excluded += 1
                continue
            if not cps:
                levels[0] += len(cands)
                continue
            poison, vl = _check_victim(cands, cps, thresholds, chain, transfer_type)
            for p in poison:
                p["victim"] = v
            res.poisoning.extend(poison)
            for k, c in vl.items():
                levels[k] += c
        del hist
    res.level_hist = dict(sorted(levels.items()))
    return res


def detect(chain: str, chain_dir: str, registry,
           thresholds: LookalikeThresholds = LookalikeThresholds(),
           workers: int | None = None) -> DetectionResult:
    res = DetectionResult(chain=chain)
    legit = sorted("0x" + a for a in registry.legit_addresses)
    logs = _completed_logs(chain_dir)
    if not logs:
        return res
    nw = workers or default_workers(len(logs))

    # Pass 1: ZTT candidates (parallel), grouped by victim.
    total = 0
    cand_by_victim: dict[str, list] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=nw, initializer=_p1_init, initargs=(legit,)) as ex:
        for chunk_total, recs in ex.map(_p1_work, logs):
            total += chunk_total
            for s, r, token, txh, li in recs:
                cand_by_victim[s].append((r, token, txh, li))
    res.total_erc20 = total
    res.ztt_candidates = sum(len(v) for v in cand_by_victim.values())
    res.victims = len(cand_by_victim)
    return _label(res, cand_by_victim, logs, legit, thresholds, nw, chain, "zero")


# --- feature extraction for the ML arbiter (candidates + sampled hard negatives) ---
def _victim_features(victim, cands, cps, thresholds, rng, neg_rate):
    """Feature rows for a victim's ZTT candidates: all near-matches (level>=2) plus a random
    sample of easy negatives. Exact prefix/suffix computed on the (<=UTILITY_CAP) sample."""
    K = max(thresholds.min_prefix, thresholds.min_suffix)
    counts = [defaultdict(int) for _ in range(MAX_LEVEL)]
    for cp in cps:
        a = cp[2:]
        for k in range(1, MAX_LEVEL + 1):
            counts[k - 1][(a[:k], a[-k:])] += 1
    cp_count, n = len(cps), len(cands)
    rows = []
    for r, token, txh, li in cands:
        a = r[2:]
        self_in = r in cps
        best = 0
        for k in range(MAX_LEVEL, 0, -1):
            if counts[k - 1].get((a[:k], a[-k:]), 0) - (1 if self_in else 0) > 0:
                best = k
                break
        if best < 2 and rng.random() >= neg_rate:
            continue
        bp = bs = 0
        for cp in cps:
            if cp == r or cp == ZERO_ADDRESS:
                continue
            sim = address_similarity(r, cp)
            if min(sim.prefix_len, sim.suffix_len) >= min(bp, bs):
                if sim.prefix_len + sim.suffix_len > bp + bs:
                    bp, bs = sim.prefix_len, sim.suffix_len
        rows.append({"victim": victim, "lookalike": r, "token": token, "tx_hash": txh,
                     "log_index": int(li), "best_level": best, "sim_prefix": bp,
                     "sim_suffix": bs, "victim_cp_count": cp_count,
                     "n_victim_candidates": n, "flagged": int(best >= K)})
    return rows


def detect_features(chain: str, chain_dir: str, registry,
                    thresholds: LookalikeThresholds = LookalikeThresholds(),
                    workers: int | None = None, neg_rate: float = 0.01, seed: int = 42):
    """Return a list of per-candidate feature dicts (all level>=2 + `neg_rate` sample of the
    rest) for training/evaluating the ML arbiter. Reuses ZTT pass-1 + victim history."""
    legit = sorted("0x" + a for a in registry.legit_addresses)
    logs = _completed_logs(chain_dir)
    if not logs:
        return []
    nw = workers or default_workers(len(logs))
    rng = random.Random(seed)

    cand_by_victim: dict[str, list] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=nw, initializer=_p1_init, initargs=(legit,)) as ex:
        for _total, recs in ex.map(_p1_work, logs):
            for s, r, token, txh, li in recs:
                cand_by_victim[s].append((r, token, txh, li))

    feats = []
    victims = list(cand_by_victim)
    for i in range(0, len(victims), VICTIM_CAP):
        vb = victims[i:i + VICTIM_CAP]
        hist = _build_history_batch(logs, legit, vb, nw)
        for v in vb:
            cps = hist.get(v)
            if cps is None or not cps:   # utility-excluded or no history
                continue
            feats.extend(_victim_features(v, cand_by_victim[v], cps, thresholds, rng, neg_rate))
        del hist
    return feats


# --- FTT (fake-token) detection: pass-1 filters transfers of impersonating fake tokens ---
_FTT_FAKE_ARR = None


def _ftt_init(fakes):
    global _FTT_FAKE_ARR
    import pyarrow as pa
    _FTT_FAKE_ARR = pa.array(fakes)
    pa.set_cpu_count(1)


def _ftt_work(lp: str):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(lp)
    recs = []
    cols = ["address", "data", "topic1", "topic2", "transaction_hash", "log_index"]
    for b in pf.iter_batches(batch_size=BATCH_ROWS, columns=cols):
        sub = b.filter(pc.is_in(b.column("address"), value_set=_FTT_FAKE_ARR))
        if not sub.num_rows:
            continue
        t1 = sub.column("topic1").to_pylist()
        t2 = sub.column("topic2").to_pylist()
        addr = sub.column("address").to_pylist()
        txh = sub.column("transaction_hash").to_pylist()
        li = sub.column("log_index").to_pylist()
        for i in range(sub.num_rows):
            s = "0x" + t1[i][-ADDRESS_HEX_LEN:]
            r = "0x" + t2[i][-ADDRESS_HEX_LEN:]
            if _excluded(s) or _excluded(r):
                continue
            recs.append((s, r, addr[i].lower(), txh[i], li[i]))
    return recs


OUTBOUND, INBOUND = "outbound", "inbound"   # which side of a fake-token log is the victim


def detect_ftt(chain: str, chain_dir: str, registry, fake_tokens: set[str],
               thresholds: LookalikeThresholds = LookalikeThresholds(),
               workers: int | None = None,
               orientation: str = OUTBOUND) -> DetectionResult:
    """FTT: transfers of impersonating FAKE tokens whose counterparty is a lookalike.

    A counterfeit contract is attacker-controlled, so it can emit a Transfer log in EITHER
    direction, and both are used in the wild:

      OUTBOUND (default, and what the published results measure) -- the log claims the VICTIM
        sent fake tokens to a lookalike: victim = sender, lookalike = receiver. Mirrors the ZTT
        orientation, where `transferFrom` fabricates an entry attributed to the victim.

      INBOUND -- the attacker sends the counterfeit token TO the victim from a lookalike of a
        real counterparty, mirroring a genuine receipt (a victim paid 1000 USDC by C sees 1000
        fake USDC arrive from a lookalike of C): victim = receiver, lookalike = sender.

    The two are not redundant: a scan in one orientation cannot fire on the other, because the
    lookalike test runs against the history of whichever side is taken as the victim. Pass-2
    history is direction-symmetric already (`_p2_work` records counterparties from both topic
    positions), so an inbound victim's received-from counterparties are present without change.

    Inputs : chain, chain_dir (completed log chunks), registry (legit tokens), fake_tokens as
             0x-lowercase contract addresses from token_meta, thresholds, worker count.
    Output : DetectionResult; `poisoning` rows carry victim/lookalike in the resolved roles, so
             downstream consumers need not know the orientation.
    Side effects: none (spawns a process pool; writes nothing).
    Failure modes: an unknown `orientation` raises rather than silently defaulting -- the two
             runs produce different populations under the same result schema, so a typo that
             quietly fell back to OUTBOUND would publish one orientation labelled as the other.
    """
    if orientation not in (OUTBOUND, INBOUND):
        raise ValueError(f"orientation must be {OUTBOUND!r} or {INBOUND!r}, got {orientation!r}")
    res = DetectionResult(chain=chain)
    legit = sorted("0x" + a for a in registry.legit_addresses)
    fakes = sorted(a.lower() for a in fake_tokens)
    logs = _completed_logs(chain_dir)
    if not logs or not fakes:
        return res
    nw = workers or default_workers(len(logs))

    inbound = orientation == INBOUND
    cand_by_victim: dict[str, list] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=nw, initializer=_ftt_init, initargs=(fakes,)) as ex:
        for recs in ex.map(_ftt_work, logs):
            for s, r, token, txh, li in recs:
                victim, counterparty = (r, s) if inbound else (s, r)
                cand_by_victim[victim].append((counterparty, token, txh, li))
    res.ztt_candidates = sum(len(v) for v in cand_by_victim.values())  # FTT candidate count
    res.victims = len(cand_by_victim)
    return _label(res, cand_by_victim, logs, legit, thresholds, nw, chain, "fake")
