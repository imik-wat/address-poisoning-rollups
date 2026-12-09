"""WP6: payout labels for fake-token lures with D2's rules (docs/WP6_DESIGN.md).

Purpose
-------
For the detection pipeline's fake-token candidates (exact impersonators, flagged at 4/4), in both orientations,
label each pair (V, r): the lure is the earliest fake row not signed by V, with a counterparty
X != r of r's displayed form contacted before it, V != r; known counterparty / success within 30
days / attempt as the label's rules. D0 (earliest fake row, no condition) beside it.

Stages (WORK/wp6/<chain>/<stage>.*; `all` runs pairs..label in order)
  pairs     candidates -> pairs.parquet (v, r, orientation, n_rows)
  logs      registry logs between V and r (step-4 scanner) -> logs.parquet
  tx        block and signer of every fake row of pairs with a non-zero V -> r transfer
            -> fake_rows.parquet
  contacts  keymatch.scan on (V, key32(r)) for those pairs -> contacts.parquet
  label     -> labels.parquet
  code      eth_getCode of the successes' r -> code.json
  report    results/wp6_ftt.json

Failure modes: raises on a missing input, a missing transaction or block time, an unresolved code
answer, a candidate file without the expected columns.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ROOT_RESULTS, STACK_RESULTS  # noqa: E402
import keymatch as km  # noqa: E402
import pairlogs  # noqa: E402
import relabel_time_respecting as rt  # noqa: E402
import success_transactions as st  # noqa: E402
import wp2c_dossier as D  # noqa: E402
from wp2a_candidates import WORK as WP2A_WORK  # noqa: E402
from paths import corpus_glob  # noqa: E402

WORK = WP2A_WORK.parent / "wp6"
CHAINS = ("arbitrum-one", "optimism", "base")
ORIENT = {"outbound": "ftt_candidates", "inbound": "ftt_inbound_candidates"}
WINDOW_S = rt.WINDOW_S
COLS = ["tx_hash", "log_index", "lookalike", "victim", "token"]


def _dir(chain: str) -> Path:
    d = WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


def candidates(chain: str, orient: str) -> pd.DataFrame:
    p = ROOT_RESULTS / f"{chain}_{ORIENT[orient]}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    if os.path.getsize(p) < 200:                    # Base inbound: no candidate
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(p, usecols=COLS, dtype=str)
    for c in ("tx_hash", "lookalike", "victim", "token"):
        df[c] = df[c].str.lower()
    return df


# ----------------------------------------------------------------------------- pure helpers
def any_payment_pairs(logs: pd.DataFrame) -> set[tuple[str, str]]:
    """Pairs with any non-zero V -> r registry transfer (a necessary condition of a success)."""
    p = logs[logs["kind"] == "payout"]
    return set(zip(p["sender"], p["receiver"]))


def label_one(rows: list[tuple[int, bool]], out_ts, back_ts, c_first, d2: bool,
              self_pair: bool) -> dict:
    """rows: (ts, signed_by_V) of the pair's fake rows. D2: signer and match conditions."""
    if d2:
        r = rt.label_pair(rows, out_ts, back_ts, c_first, True)
        if self_pair and r["class"] == "poisoning_success":
            r = {**r, "class": "self_pair"}
        return r
    return rt.label_pair([(t, False) for t, _ in rows], out_ts, back_ts, rt.NEG_INF, False)


def block_times(chain: str, blocks: np.ndarray) -> dict[int, int]:
    """Block number -> timestamp from the corpus chunks (chunk names give [start, end))."""
    want = np.unique(np.asarray(blocks, dtype=np.int64))
    out: dict[int, int] = {}
    for c in sorted(corpus_glob(st.CORPUS, chain)):
        a, b = int(c.name.split("_")[1]), int(c.name.split("_")[2])
        sel = want[(want >= a) & (want < b)]
        if not len(sel):
            continue
        t = pq.read_table(c / "blocks.parquet", columns=["number", "timestamp"],
                          filters=[("number", "in", sel.tolist())]).to_pandas()
        for n, ts in zip(t["number"], t["timestamp"]):
            out[int(n)] = int(ts, 16) if str(ts).startswith("0x") else int(ts)
    missing = set(want.tolist()) - set(out)
    if missing:
        raise ValueError(f"{chain}: {len(missing)} blocks without a time, e.g. {sorted(missing)[:3]}")
    return out


# ----------------------------------------------------------------------------- stages
def stage_pairs(chain: str) -> dict:
    parts = []
    for o in ORIENT:
        c = candidates(chain, o)
        g = c.groupby(["victim", "lookalike"]).size().rename("n_rows").reset_index()
        parts.append(g.assign(orientation=o))
    df = pd.concat(parts, ignore_index=True).rename(columns={"victim": "v", "lookalike": "r"})
    df.to_parquet(_dir(chain) / "pairs.parquet", index=False)
    return {o: int((df["orientation"] == o).sum()) for o in ORIENT}


def stage_logs(chain: str, workers: int) -> dict:
    df = pd.read_parquet(_dir(chain) / "pairs.parquet")
    pairs = set(zip(df["v"], df["r"]))
    padded = {st.pad(a) for p in pairs for a in p}
    legit = {"0x" + a for a in st.registry.load_token_registry(chain).legit_addresses}
    chunks = [str(c) for c in sorted(corpus_glob(st.CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(st._scan_chunk, [(c, padded, legit, pairs)
                                                         for c in chunks]), 1):
            rows.extend(part)
            print(f"  {chain}: logs chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    out = pd.DataFrame(rows, columns=["sender", "receiver", "token", "data", "tx_hash",
                                      "log_index", "block_number", "ts", "kind"])
    out.to_parquet(_dir(chain) / "logs.parquet", index=False)
    return {"logs": int(len(out)), "pairs_with_payment": len(any_payment_pairs(out))}


def stage_tx(chain: str) -> dict:
    st.load_env_token()
    from src import fetch_hypersync_tx as ftx
    from hypersync import TransactionField as F
    keep = any_payment_pairs(pd.read_parquet(_dir(chain) / "logs.parquet"))
    rows = []
    for o in ORIENT:
        c = candidates(chain, o)
        m = pd.MultiIndex.from_arrays([c["victim"], c["lookalike"]]).isin(keep)
        rows.append(c[m].assign(orientation=o))
    fr = pd.concat(rows, ignore_index=True)
    if fr.empty:
        fr.assign(block_number=[], ts=[], signer=[]).to_parquet(_dir(chain) / "fake_rows.parquet")
        return {"fake_rows": 0}
    hashes = sorted(set(fr["tx_hash"]))
    res = ftx.query_transactions_verified(chain, ftx.hash_selections(hashes),
                                          require_fields=["from"], from_block=0,
                                          to_block=D.corpus_end_block(chain) + 1,
                                          fields=[F.HASH, F.BLOCK_NUMBER, F.FROM])
    s = st.tx_summary(chain, hashes, res["table"], res.get("field_coverage"), res.get("rounds"))
    if s["missing"]:
        raise ValueError(f"{chain}: {s['missing']} transactions missing")
    t = res["table"].to_pandas()
    info = {st.hex_of(h): (int(b), st.hex_of(f)) for h, b, f in
            zip(t["hash"], t["block_number"], t["from"])}
    fr["block_number"] = [info[h][0] for h in fr["tx_hash"]]
    fr["signer"] = [info[h][1] for h in fr["tx_hash"]]
    bt = block_times(chain, fr["block_number"].to_numpy())
    fr["ts"] = [bt[int(b)] for b in fr["block_number"]]
    fr.to_parquet(_dir(chain) / "fake_rows.parquet", index=False)
    return {"fake_rows": int(len(fr)), "transactions": len(hashes)}


def stage_contacts(chain: str, workers: int) -> dict:
    fr = pd.read_parquet(_dir(chain) / "fake_rows.parquet")
    p = fr[["victim", "lookalike"]].drop_duplicates()
    if p.empty:
        pd.DataFrame(columns=["victim", "lookalike", "t_other"]).to_parquet(
            _dir(chain) / "contacts.parquet")
        return {"targets": 0}
    v = np.array([a[2:] for a in p["victim"]], dtype="S40")
    r = np.array([a[2:] for a in p["lookalike"]], dtype="S40")
    victims = np.unique(v)
    tk = km.target(np.searchsorted(victims, v), km.key32(r))
    legit = sorted("0x" + a for a in st.registry.load_token_registry(chain).legit_addresses)
    m = km.scan(chain, victims, np.unique(tk), legit, _dir(chain), workers, "wp6").set_index("tk")
    j = pd.DataFrame({"tk": tk}).join(m, on="tk")
    p = p.assign(t_other=km.first_other_than(r, j["x1"].to_numpy(), j["t1"].to_numpy(),
                                             j["x2"].to_numpy(), j["t2"].to_numpy()))
    p.to_parquet(_dir(chain) / "contacts.parquet", index=False)
    return {"targets": int(len(np.unique(tk))), "pairs": int(len(p))}


def stage_label(chain: str) -> dict:
    pairs = pd.read_parquet(_dir(chain) / "pairs.parquet")
    logs = pd.read_parquet(_dir(chain) / "logs.parquet")
    fr = pd.read_parquet(_dir(chain) / "fake_rows.parquet")
    ct = pd.read_parquet(_dir(chain) / "contacts.parquet")
    keep = any_payment_pairs(logs)
    t_other = {(a, b): float(t) for a, b, t in zip(ct["victim"], ct["lookalike"], ct["t_other"])}
    lg = pairlogs.by_pair(logs, keep)          # kinds relative to each pair (reverse pairs)
    fg = dict(tuple(fr.groupby(["victim", "lookalike", "orientation"]))) if len(fr) else {}
    stable = {t for t, s in D.load_pricer(chain).symbols.items() if s in D.STABLE_SYMBOLS}
    dec = D.load_pricer(chain).decimals
    out = []
    for v, r, o in pairs[["v", "r", "orientation"]].itertuples(index=False):
        row = {"v": v, "r": r, "orientation": o, "d0": "no_later_payment",
               "d2": "no_later_payment", "loss_F": 0.0, "delay_s": None}
        if (v, r) in keep:
            f = fg.get((v, r, o))
            if f is None:
                raise ValueError(f"{chain}: no fake rows for kept pair {(v, r, o)}")
            rows = [(int(t), s == v) for t, s in zip(f["ts"], f["signer"])]
            g = lg[(v, r)]
            out_ts = [int(t) for t in g.loc[g["kind"] == "payout", "ts"]]
            back_ts = [int(t) for t in g.loc[g["kind"] == "return", "ts"]]
            tf = t_other.get((v, r), float(km.INF))
            cf = None if tf >= km.INF else tf
            row["d0"] = label_one(rows, out_ts, back_ts, None, False, False)["class"]
            d2 = label_one(rows, out_ts, back_ts, cf, True, v == r)
            row["d2"] = d2["class"]
            if d2["class"] == "poisoning_success":
                tp = d2["poison_ts"]
                p = g[(g["kind"] == "payout") & (g["ts"] > tp) & (g["ts"] <= tp + WINDOW_S)]
                row["loss_F"] = float(sum(int(d, 16) / 10 ** dec[t.lower()]
                                          for t, d in zip(p["token"], p["data"])
                                          if t.lower() in stable))
                row["delay_s"] = int(d2["payout_ts"] - tp)
        out.append(row)
    df = pd.DataFrame(out)
    df.to_parquet(_dir(chain) / "labels.parquet", index=False)
    return {o: {"d0": g["d0"].value_counts().to_dict(), "d2": g["d2"].value_counts().to_dict()}
            for o, g in df.groupby("orientation")}


def accept_code(answers: list[dict], err_key: str) -> dict | None:
    """One address's answers from successive endpoints -> accepted record or None.

    A non-empty code answer is accepted at once; an empty one ("0x", no code) only when a second
    endpoint also answers empty (codemeta's rule: an empty answer is a positive claim).
    """
    ok = [x for x in answers if err_key not in x]
    if any(not x["empty"] for x in ok):
        return next(x for x in ok if not x["empty"])
    return ok[0] if len(ok) >= 2 else None


def stage_code(chain: str) -> dict:
    from src import codemeta, token_meta
    lab = pd.read_parquet(_dir(chain) / "labels.parquet")
    addrs = sorted(set(lab.loc[lab["d2"] == "poisoning_success", "r"]))
    answers: dict[str, list[dict]] = {a: [] for a in addrs}
    for ep in token_meta.rpc_chain_for(chain):
        todo = [a for a in addrs if accept_code(answers[a], codemeta.RPC_ERROR) is None]
        if not todo:
            break
        for a, x in codemeta._sweep(todo, ep, 10, 0.25).items():
            answers[a].append(x)
    out, bad = {}, []
    for a in addrs:
        x = accept_code(answers[a], codemeta.RPC_ERROR)
        if x is None:
            bad.append(a)
        else:
            out[a] = {"has_code": not x["empty"], "code_len_bytes": x["code_len_bytes"]}
    if bad:
        raise ValueError(f"{chain}: no confirmed code answer for {len(bad)} addresses")
    (_dir(chain) / "code.json").write_text(json.dumps(out, indent=1) + "\n")
    return {"successes_r": len(out), "with_code": sum(x["has_code"] for x in out.values())}


EIP7702_LEN = 23  # bytes of an EIP-7702 delegation designator (0xef0100 + 20-byte address)


def success_pairs(lab: pd.DataFrame, zero: set, dust: set, code: dict) -> pd.DataFrame:
    """Distinct (V, r) of the D2 successes in either orientation, with their overlap.

    zero: (V, L) of the zero-value D2 successes; dust: (V, L) of the dust-lure successes (WP3);
    code: r -> {"has_code": bool}. A pair successful in both orientations counts once, with the
    larger loss (the two orientations share the same payments). Returns one row per pair with
    in_zero, in_dust, has_code, loss_F and orientations ("inbound", "outbound" or both).
    """
    s = lab[lab["d2"] == "poisoning_success"].assign(v=lambda d: d["v"].str.lower(),
                                                     r=lambda d: d["r"].str.lower())
    if s.empty:
        return pd.DataFrame(columns=["v", "r", "in_zero", "in_dust", "has_code", "code_len",
                                     "loss_F", "orientations"])
    g = s.groupby(["v", "r"]).agg(loss_F=("loss_F", "max"),
                                  orientations=("orientation", lambda x: "+".join(sorted(set(x)))))
    g = g.reset_index()
    g["in_zero"] = [(a, b) in zero for a, b in zip(g["v"], g["r"])]
    g["in_dust"] = [(a, b) in dust for a, b in zip(g["v"], g["r"])]
    missing = sorted(set(g["r"]) - set(code))
    if missing:
        raise ValueError(f"no code answer for {len(missing)} successful r")
    g["has_code"] = [bool(code[r]["has_code"]) for r in g["r"]]
    g["code_len"] = [int(code[r].get("code_len_bytes") or 0) for r in g["r"]]
    return g


def overlap_summary(g: pd.DataFrame) -> dict:
    new = g[~g["in_zero"] & ~g["in_dust"]]
    return {"success_pairs": int(len(g)), "also_zero_value_d2": int(g["in_zero"].sum()),
            "dust_only": int((~g["in_zero"] & g["in_dust"]).sum()),
            "new_pairs": int(len(new)), "new_loss_F_usd": round(float(new["loss_F"].sum()), 2),
            "new_loss_F_max_usd": round(float(new["loss_F"].max()), 2) if len(new) else 0.0,
            "new_with_code": int(new["has_code"].sum()),
            "with_code": int(g["has_code"].sum()),
            "with_code_also_zero_value_d2": int((g["has_code"] & g["in_zero"]).sum()),
            "with_code_len_7702": int((g["has_code"] & (g["code_len"] == EIP7702_LEN)).sum()),
            "loss_F_usd": round(float(g["loss_F"].sum()), 2)}


def _zero_and_dust(chain: str) -> tuple[set, set]:
    z = pd.read_csv(STACK_RESULTS / f"relabel_{chain}_labels.csv", dtype=str,
                    usecols=["victim", "lookalike", "d2_class"])
    m = z["d2_class"] == "poisoning_success"
    zero = set(zip(z.loc[m, "victim"].str.lower(), z.loc[m, "lookalike"].str.lower()))
    d = pd.read_parquet(WORK.parent / "wp3_dust" / chain / "labels.parquet",
                        columns=["v", "l", "class"])
    m = d["class"] == "poisoning_success"
    return zero, set(zip(d.loc[m, "v"].str.lower(), d.loc[m, "l"].str.lower()))


def d0_only_profile(lab: pd.DataFrame, fr: pd.DataFrame, orientation: str) -> dict:
    """D0 successes of one orientation that D2 does not count, by D2 class, and for those with no
    counterparty of r's displayed form ("no_time_respecting_poison") how many victims, recipients,
    counterfeit contracts and transaction signers their fake rows involve.

    lab: labels.parquet (v, r, orientation, d0, d2); fr: fake_rows.parquet (victim, lookalike,
    token, signer, orientation). Pure; raises if such a pair has no fake row.
    """
    g = lab[(lab["orientation"] == orientation) & (lab["d0"] == "poisoning_success")
            & (lab["d2"] != "poisoning_success")]
    nm = g[g["d2"] == "no_time_respecting_poison"]
    f = fr[fr["orientation"] == orientation].merge(
        nm[["v", "r"]], left_on=["victim", "lookalike"], right_on=["v", "r"])
    if len(nm) and len(f[["v", "r"]].drop_duplicates()) != len(nm):
        raise ValueError(f"{orientation}: D0-only pairs without fake rows")
    return {"d0_not_d2": int(len(g)),
            "by_d2_class": {k: int(v) for k, v in g["d2"].value_counts().items()},
            "no_match_pairs": int(len(nm)), "no_match_victims": int(nm["v"].nunique()),
            "no_match_recipients": int(nm["r"].nunique()),
            "no_match_contracts": int(f["token"].nunique()),
            "no_match_signers": int(f["signer"].nunique())}


def report(chains=CHAINS) -> dict:
    res = {"design": "docs/WP6_DESIGN.md", "window_days": WINDOW_S // 86_400, "chains": {}}
    for c in chains:
        lab = pd.read_parquet(_dir(c) / "labels.parquet")
        code = json.loads((_dir(c) / "code.json").read_text())
        res["chains"][c] = {}
        for o, g in lab.groupby("orientation"):
            s = g[g["d2"] == "poisoning_success"]
            d = s["delay_s"].dropna().to_numpy(dtype=float)
            res["chains"][c][o] = {
                "pairs": int(len(g)),
                "pairs_with_any_payment": int((g["d0"] != "no_later_payment").sum()),
                "d0": {k: int(v) for k, v in g["d0"].value_counts().items()},
                "d2": {k: int(v) for k, v in g["d2"].value_counts().items()},
                "d2_successes": int(len(s)),
                "d2_loss_F_usd": round(float(s["loss_F"].sum()), 2),
                "d2_delay_median_s": float(np.median(d)) if len(d) else None,
                "d2_successes_r_with_code": int(sum(code[r]["has_code"] for r in s["r"]))}
        fr = pd.read_parquet(_dir(c) / "fake_rows.parquet")
        for o in res["chains"][c]:
            res["chains"][c][o]["d0_only"] = d0_only_profile(lab, fr, o)
        zero, dust = _zero_and_dust(c)
        res["chains"][c]["pairs_overlap"] = overlap_summary(success_pairs(lab, zero, dust, code))
    keys = ("success_pairs", "also_zero_value_d2", "dust_only", "new_pairs", "new_loss_F_usd",
            "new_with_code", "with_code", "with_code_also_zero_value_d2", "with_code_len_7702",
            "loss_F_usd")
    res["pooled_pairs_overlap"] = {k: round(sum(res["chains"][c]["pairs_overlap"][k]
                                                for c in chains), 2) for k in keys}
    res["pooled_pairs_overlap"]["new_loss_F_max_usd"] = max(
        res["chains"][c]["pairs_overlap"]["new_loss_F_max_usd"] for c in chains)
    res["note"] = ("pairs_overlap counts distinct (V, r) once over both orientations; successes "
                   "are not yet validated by reading (design)")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["pairs", "logs", "tx", "contacts", "label", "code", "all",
                                      "report"])
    ap.add_argument("chains", nargs="*", default=list(CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "report":
        (STACK_RESULTS / "wp6_ftt.json").write_text(json.dumps(report(tuple(a.chains)),
                                                               indent=1) + "\n")
        print("wrote results/wp6_ftt.json")
        return 0
    stages = (["pairs", "logs", "tx", "contacts", "label", "code"] if a.stage == "all"
              else [a.stage])
    for c in a.chains:
        for s in stages:
            fn = {"pairs": lambda: stage_pairs(c), "logs": lambda: stage_logs(c, a.workers),
                  "tx": lambda: stage_tx(c), "contacts": lambda: stage_contacts(c, a.workers),
                  "label": lambda: stage_label(c), "code": lambda: stage_code(c)}[s]
            r = fn()
            (_dir(c) / f"{s}_summary.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
            print(f"{c} {s}: {json.dumps(r, default=str)[:400]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
