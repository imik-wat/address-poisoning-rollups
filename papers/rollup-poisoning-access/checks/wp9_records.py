"""WP9, first step: provenance, parameters, registry and a manifest of results (docs/WP9_DESIGN.md).

Purpose: write the records the reproducibility section and appendix are built from. Every value is
read from the corpus, a result file, a log or the code that uses it; nothing is typed.

Outputs (results/ of this tree): wp9_provenance.json, wp9_parameters.json, wp9_registry.csv,
wp9_environment.json, MANIFEST.json; with --manifest-only MANIFEST.json alone (the others need
the corpus), exit 1 if a file has no known writer. Failure modes: raises on a missing input, an unfinished chunk or a chunk gap, a
registry token of a valued kind without decimals. Local paths are never written (only names
relative to the repository or the corpus).
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TREE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TREE / "scripts"))
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
import wp2c_dossier as D  # noqa: E402  (puts analysis/ on sys.path)
import success_transactions as st  # noqa: E402
from paths import corpus_glob  # noqa: E402

CHAINS = ("arbitrum-one", "optimism", "base", "zksync-era", "polygon-zkevm")

# writer of each result file, by name pattern (first match wins); run logs are written by the
# shell around the named script
WRITERS = [
    (r"^relabel_", "checks/relabel_time_respecting.py"),
    (r"^wp2b_capbound\.json$", "checks/wp2b_label.py"),
    (r"^wp2b_run\.log$", "checks/wp2b_label.py (run log)"),
    (r"^wp2b_", "checks/wp2b_label.py"),
    (r"^wp2a_reclassify\.log$", "checks/wp2a_candidates.py (run log)"),
    (r"^wp2a_", "checks/wp2a_candidates.py"),
    (r"^victim_logs_", "checks/victim_families.py"),
    (r"^families_", "checks/victim_families.py"),
    (r"^success_", "checks/success_transactions.py"),
    (r"^signers_", "checks/classify_transactions.py"),
    (r"^lookahead_anytoken_", "checks/lookahead_anytoken.py"),
    (r"^lookahead_", "checks/lookahead_matching.py"),
    (r"^wp2c_manifest\.json$", "checks/wp2c_*.py (several stages update it)"),
    (r"^wp2c\.json$", "checks/wp2c_analyse.py"),
    (r"^wp2c_audit_matrix\.json$", "checks/wp2c_audit_matrix.py"),
    (r"^wp2c_by_reader\.json$", "checks/wp2c_by_reader.py"),
    (r"^wp2c_f_q2\.json$", "checks/wp2c_f_q2.py"),
    (r"^wp1_reconcile_ftt\.json$", "checks/wp1_reconcile_ftt.py"),
    (r"^d0_ablation\.json$", "checks/d0_ablation.py"),
    (r"^prior_labels_corpus\.json$", "checks/prior_labels_corpus.py"),
    (r"^corpus_relation\.json$", "checks/corpus_relation.py"),
    (r"^label_nesting\.json$", "checks/label_nesting.py"),
    (r"^dust_known_sensitivity\.json$", "checks/dust_known_sensitivity.py"),
    (r"^wp11_removed", "checks/wp11_removed.py"),
    (r"^wp11_failure", "checks/wp11_failure.py"),
    (r"^wp1_reconcile", "checks/wp1_reconcile.py"),
    (r"^wp2d_losses", "checks/wp2d_losses.py"),
    (r"^wp2d_window", "checks/wp2d_window.py"),
    (r"^wp3_recall", "checks/wp3_recall.py"),
    (r"^wp3_invisible", "checks/wp3_invisible.py"),
    (r"^wp3_dust", "checks/wp3_dust.py"),
    (r"^wp4_null", "checks/wp4_null.py"),
    (r"^wp5_exposure", "checks/wp5_exposure.py"),
    (r"^wp5_volume_check", "checks/wp5_volume_check.py"),
    (r"^wp6_ftt", "checks/wp6_ftt.py"),
    (r"^wp7_counterfactual", "checks/wp7_counterfactual.py"),
    (r"^wp9_|^MANIFEST\.json$", "checks/wp9_records.py"),
    (r"^corpus_index\.json$", "checks/corpus_index.py"),
]


def writer_of(name: str) -> str | None:
    for pat, w in WRITERS:
        if re.search(pat, name):
            return w
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_last(path: Path) -> str | None:
    r = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(path)], cwd=TREE,
                       capture_output=True, text=True)
    return r.stdout.strip() or None


# ----------------------------------------------------------------------------- provenance
def pull_dates(log_text: str) -> dict[str, str]:
    """Date each chain's pull completed: the first '<date> <time> [<chain>] COMPLETE' line."""
    out: dict[str, str] = {}
    for m in re.finditer(r"^(\d{4}-\d{2}-\d{2}) \S+ \[([a-z-]+)\] COMPLETE$", log_text, re.M):
        out.setdefault(m.group(2), m.group(1))
    return out


def chain_provenance(chain: str, dates: dict[str, str]) -> dict:
    import pyarrow.parquet as pq
    cs = sorted(corpus_glob(D.CORPUS, chain), key=lambda c: int(c.name.split("_")[1]))
    if not cs:
        raise FileNotFoundError(f"no corpus for {chain}")
    rng = [(int(c.name.split("_")[1]), int(c.name.split("_")[2])) for c in cs]
    if rng[0][0] != 0 or any(a[1] != b[0] for a, b in zip(rng, rng[1:])):
        raise ValueError(f"{chain}: chunk ranges have a gap")
    if not all((c / "_DONE").exists() for c in cs):
        raise ValueError(f"{chain}: unfinished chunk")
    import wp2d_window as wd
    end = wd.corpus_end_blocks(chain)
    if end["end_block"] != rng[-1][1] - 1:
        raise ValueError(f"{chain}: end block disagrees with the chunk names")
    vf = ROOT_RESULTS / f"{chain}_token_volumes.csv"
    vol = pd.read_csv(vf, dtype={"token": str}) if vf.exists() else None
    legit = {"0x" + a.lower() for a in st.registry.load_token_registry(chain).legit_addresses}
    det = json.loads((ROOT_RESULTS / f"{chain}_detection.json").read_text())
    return {"source": endpoint_of(chain),
            "first_block": rng[0][0], "last_block": rng[-1][1] - 1,
            "last_log_block": end["last_log_block"],
            "last_log_time_utc": D.utc(end["last_log_ts"]), "chunks": len(cs),
            "pull_completed": dates.get(chain),
            "transfer_logs": None if vol is None else int(vol["count"].sum()),
            "registry_transfer_logs": None if vol is None else int(
                vol.loc[vol["token"].str.lower().isin(legit), "count"].sum()),
            "transfer_logs_note": None if vol is not None else
            f"no {chain}_token_volumes.csv in the main results; not counted",
            "erc20_transfers": det["total_erc20_transfers"],
            "registry_tokens": len(legit)}


def endpoint_of(chain: str) -> str:
    src = (TREE.parent.parent / "analysis" / "src" / "fetch_hypersync.py").read_text()
    m = re.search(rf'"{re.escape(chain)}":\s*"(https://[^"]+)"', src)
    if not m:
        raise ValueError(f"no HyperSync endpoint for {chain}")
    return m.group(1)


def provenance() -> dict:
    from src import prices
    log = (D.CORPUS / "_pull.log").read_text(errors="replace")
    dates = pull_dates(log)
    series, man = prices.load_snapshot(D.PRICE_DIR)
    days = sorted(series.closes)
    out = {"client": {"hypersync": md.version("hypersync"), "pyarrow": md.version("pyarrow"),
                      "pandas": md.version("pandas")},
           "chains": {c: chain_provenance(c, dates) for c in CHAINS},
           "storage_note": ("compressing the last Base chunk failed after the corpus moved (pull "
                            "log: compaction reported problems, originals left intact); the chunk "
                            "is stored uncompressed and is complete")
           if "[base] compaction reported problems" in log else None,
           "prices": {"source": "Coinbase Exchange ETH-USD daily close",
                      "sha256": D.PRICE_SHA256, "first_day": days[0], "last_day": days[-1],
                      "snapshot_manifest": {k: v for k, v in (man or {}).items()
                                            if not str(v).startswith("/")}},
           "registry": {k: v for k, v in json.loads(
               (D.ANALYSIS / "config" / "tokens.json").read_text()).get("_meta", {}).items()},
           "decimals_read_from_chain": {f"{c}:{t}": d for (c, t), d in
                                        __import__("wp5_exposure").DECIMALS_FETCHED.items()}}
    return out


# ----------------------------------------------------------------------------- parameters
def observed_sampling() -> dict:
    """Sampled share of the rows at levels 0 and 1 in each chain's feature file (the code default
    is 0.01; the Base file was written with a smaller rate), from WP4's weights."""
    w4 = json.loads((STACK_RESULTS / "wp4_null.json").read_text())["chains"]
    return {c: {lv: round(1 / float(wt), 6) for lv, wt in v["sampling_weights_levels_0_1"].items()}
            for c, v in w4.items() if "sampling_weights_levels_0_1" in v}


def parameters() -> dict:
    from src import detect, heuristic, labeling
    import wp2d_losses, wp2d_window, wp3_dust, wp3_recall, wp4_null, wp7_counterfactual
    import wp2c_items
    sig = inspect.signature(detect.detect_features).parameters
    lt = heuristic.LookalikeThresholds()
    return {
        "detector": {"utility_cap": detect.UTILITY_CAP,
                     "systemic_leading_zeros": detect.EXCLUDE_LEADING_ZEROS,
                     "min_prefix": lt.min_prefix, "min_suffix": lt.min_suffix,
                     "levels_tracked": detect.MAX_LEVEL,
                     "feature_sample_rate_levels_0_1": sig["neg_rate"].default,
                     "feature_sample_seed": sig["seed"].default,
                     "feature_sample_rate_observed": observed_sampling()},
        "label": {"payout_window_s": labeling.PAYOUT_WINDOW_S},
        "wp2c": {"seed_sample": wp2c_items.SEED_SAMPLE, "seed_shuffle": wp2c_items.SEED_SHUFFLE},
        "wp2d": {"thresholds_usd": list(wp2d_losses.THRESHOLDS),
                 "top_incidents": [str(k) for k in wp2d_losses.TOP_INCIDENTS],
                 "top_victims": list(wp2d_losses.TOP_VICTIMS),
                 "windows_days": list(wp2d_window.WINDOWS_D),
                 "censoring_recent_days": wp2d_window.RECENT_D},
        "wp3": {"seed": wp3_recall.SEED, "bootstrap": wp3_recall.BOOT,
                "bootstrap_cluster": "candidate address r",
                "dust_usd": wp3_dust.DUST_USD, "weth_prefilter_min_price": wp3_dust.WETH_MIN_PRICE},
        "wp4": {"beyond_chance_share": wp4_null.BEYOND, "fit_tolerance": wp4_null.FIT_TOL},
        "wp7": {"symmetric_displays": list(wp7_counterfactual.SYMMETRIC),
                "survey_displays": {k: list(v) for k, v in
                                    wp7_counterfactual.SURVEY_DISPLAYS.items()}}}


# ----------------------------------------------------------------------------- registry
def registry_rows() -> pd.DataFrame:
    import wp5_exposure
    reg = json.loads((D.ANALYSIS / "config" / "tokens.json").read_text())["chains"]
    dec = json.loads((D.ANALYSIS / "config" / "token_decimals.json").read_text())
    rows = []
    for c in CHAINS:
        known = {}
        for k, v in dec.get(c, {}).items():
            d = v.get("decimals") if isinstance(v, dict) else v
            if d is not None:
                known[k.lower()] = int(d)
        for k, v in reg[c].items():
            t, sym = k.lower(), str(v.get("symbol", "")).upper()
            d, src = known.get(t), "analysis/config/token_decimals.json"
            if d is None and (c, t) in wp5_exposure.DECIMALS_FETCHED:
                d, src = wp5_exposure.DECIMALS_FETCHED[(c, t)], "eth_call decimals(), 2 Dec 2026"
            valued = ("stablecoin at $1" if sym in D.STABLE_SYMBOLS else
                      "ETH-USD daily close" if sym == "WETH" else "unpriced")
            if valued != "unpriced" and d is None:
                raise ValueError(f"{c}: valued token {t} without decimals")
            rows.append({"chain": c, "token": t, "symbol": sym, "decimals": d,
                         "decimals_source": src if d is not None else None, "valued": valued})
    return pd.DataFrame(rows).sort_values(["chain", "symbol", "token"])


# ----------------------------------------------------------------------------- environment
CHUNK_FILES = ("logs.parquet", "blocks.parquet")


def corpus_sizes(root: Path, chains=CHAINS) -> dict:
    """Per chain: number of chunk folders and bytes on disk of their log and block files (file
    sizes only; nothing is read). Raises on a chunk without its _DONE marker or a chunk file."""
    out = {}
    for c in chains:
        chunks = corpus_glob(root, c)
        size = {f: 0 for f in CHUNK_FILES}
        for ch in chunks:
            if not (ch / "_DONE").exists():
                raise ValueError(f"{c}: unfinished chunk {ch.name}")
            for f in CHUNK_FILES:
                if not (ch / f).is_file():
                    raise FileNotFoundError(f"{c}: {ch.name} has no {f}")
                size[f] += (ch / f).stat().st_size
        out[c] = {"chunks": len(chunks), "logs_bytes": size["logs.parquet"],
                  "blocks_bytes": size["blocks.parquet"]}
    return out


def _cmd(*args: str) -> str:
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def machine() -> dict:
    """The workstation the records are written on (macOS sysctl and sw_vers); raises elsewhere."""
    return {"cpu": _cmd("sysctl", "-n", "machdep.cpu.brand_string"),
            "cores": int(_cmd("sysctl", "-n", "hw.ncpu")),
            "memory_bytes": int(_cmd("sysctl", "-n", "hw.memsize")),
            "os": "macOS " + _cmd("sw_vers", "-productVersion")}


def environment() -> dict:
    return {"note": ("workstation on which the corpus was pulled and every stage ran, as recorded "
                     "when this file was written; corpus sizes are file sizes of the chunk files"),
            "machine": machine(),
            "software": {"python": sys.version.split()[0],
                         **{k: md.version(k) for k in ("numpy", "pandas", "pyarrow", "hypersync")}},
            "corpus": corpus_sizes(st.CORPUS)}


# ----------------------------------------------------------------------------- manifest
def manifest(results: Path) -> dict:
    out = {}
    for p in sorted(results.iterdir()):
        if p.name.startswith("._") or not p.is_file() or p.name == "MANIFEST.json":
            continue
        w = writer_of(p.name)
        script = w.split(" ")[0] if w and "*" not in w else None
        out[p.name] = {"sha256": sha256(p), "bytes": p.stat().st_size, "writer": w,
                       "file_commit": git_last(p),
                       "writer_commit": git_last(TREE / script) if script else None}
    return {"files": out, "unmapped": sorted(k for k, v in out.items() if v["writer"] is None)}


def write_manifest() -> dict:
    m = manifest(STACK_RESULTS)
    (STACK_RESULTS / "MANIFEST.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def main() -> int:
    if sys.argv[1:] == ["--manifest-only"]:     # the other records need the corpus
        m = write_manifest()
        print(f"wrote manifest ({len(m['files'])} files, {len(m['unmapped'])} unmapped)")
        return 1 if m["unmapped"] else 0
    if sys.argv[1:]:
        raise SystemExit("usage: wp9_records.py [--manifest-only]")
    (STACK_RESULTS / "wp9_provenance.json").write_text(json.dumps(provenance(), indent=1) + "\n")
    (STACK_RESULTS / "wp9_parameters.json").write_text(json.dumps(parameters(), indent=1) + "\n")
    registry_rows().to_csv(STACK_RESULTS / "wp9_registry.csv", index=False)
    (STACK_RESULTS / "wp9_environment.json").write_text(json.dumps(environment(), indent=1) + "\n")
    m = write_manifest()
    print(f"wrote provenance, parameters, registry, environment, manifest ({len(m['files'])} files, "
          f"{len(m['unmapped'])} unmapped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
