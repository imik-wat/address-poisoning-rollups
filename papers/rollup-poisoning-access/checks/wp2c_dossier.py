"""WP2c dossiers and mechanical answers (docs/WP2C_PROTOCOL.md section 4, Amendment 1).

Purpose
-------
For every item drawn by `wp2c_items.py` (main study and pilot), gather the evidence of section 4
(as extended by A1.10), apply the rules of `wp2c_rules.py`, render one Markdown dossier with no
free text, and record the mechanical answers in a file the raters do not open. Every dossier row
carries an identifier (T timeline, N native value, O L's outflows, F L's inflows, A V's other
activity); a dossier is written only if every row a mechanical answer cites appears in it.

Stages (each per chain; outputs under WORK/<chain>/, see wp2c_items.WORK)
  lscan   corpus scan: every ERC-20-width Transfer log touching an item's L    -> l_logs.parquet
  plan    the transactions whose signer and selector the dossiers show           -> tx_hashes.txt
  tx      HyperSync: those transactions, and every transaction with native value between V and
          a family member or into L (status 1 only)                              -> txs.parquet,
                                                                                    native.parquet
  code    eth_getCode of every V and L (empty answers confirmed on a second endpoint) -> code.json
  build   evidence, mechanical answers, dossiers -> WORK/dossiers/<item>.md, WORK/<chain>/mechanical.csv

Inputs: WORK/items.csv and WORK/pilot.csv; results/victim_logs_<chain>.parquet (every ERC-20-width
Transfer log touching the victim of a D0 success, from victim_families.py); the corpus; HyperSync; the
chain RPCs; the price snapshot pinned in A1.1; this worktree's registry and decimals.

Failure modes (loud): an item whose family lacks L, a payment row not found, a V-L row before the
payment without a signer, a transaction missing from HyperSync, a code lookup below full coverage
(an unknown answer is kept as None and routes the item), a price snapshot with another hash, a
missing price day, a cited row absent from the dossier, an existing dossier (written once).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import ANALYSIS, CORPUS, MAIN, STACK_RESULTS  # noqa: E402
sys.path.insert(0, str(ANALYSIS))
import wp2c_items as I  # noqa: E402
import wp2c_rules as R  # noqa: E402
from paths import corpus_glob  # noqa: E402

DAY = 86_400
WINDOW_S = 30 * DAY            # section 4.3: t_a - 30 d to payment + 30 d
OTHER_S = DAY                  # section 4.4
OTHER_CAP = 200
STABLE_SYMBOLS = {"USDC", "USDC.E", "USDT", "USDT0", "DAI", "USDBC"}   # victim_families
PRICE_DIR = MAIN / "papers" / "operator-economics" / "data" / "prices"
PRICE_SHA256 = "2ea3342135feb11a7e78b6d7ac6a1514fe1eb5777e355b0efc41d02897f84465"   # A1.1
OUTSIDE_CLASSES = ("value from V", "value to V, $1 or more", "value to V, below $1",
                   "value to V, unpriced", "zero-value", "token outside the registry")
LOG_COLS = ["sender", "receiver", "token", "value_hex", "is_zero", "tx_hash", "log_index",
            "block_number", "ts", "is_registry"]
ROW_ID = re.compile(r"\b([TNOFGA]\d{4,})\b")     # Amendment 6, A6.4: five digits occur
NATIVE_COLS = ["src", "dst", "hash", "value", "block_number", "transaction_index", "ts"]

# Configuration of one study's build. The main study keeps these defaults; stratum F of Amendment 9
# (checks/wp2c_f.py) sets them, with wp2c_items.WORK, to build its items in a folder of their own.
ITEM_FILES: tuple[str, ...] = ("items.csv", "pilot.csv")     # item lists in WORK


def victim_logs_file(chain: str) -> Path:
    """Every ERC-20-width Transfer log touching a victim of the items (main: victim_families.py)."""
    return STACK_RESULTS / f"victim_logs_{chain}.parquet"


MANIFEST_KEY = "dossiers"                                    # block of wp2c_manifest.json


def key(a: str) -> tuple[str, str]:
    return a[2:6], a[-4:]


def utc(ts: int) -> str:
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------- prices
@dataclass
class Pricer:
    """Registry symbols and decimals of one chain, and the daily ETH close (A1.1)."""
    symbols: dict[str, str]
    decimals: dict[str, int]
    close: Callable[[str], float]

    def registry(self, token: str | None) -> bool:
        return token is not None and token in self.symbols

    def usd(self, token: str | None, raw: int, ts: int) -> float | None:
        day = dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).date().isoformat()
        if token is None:
            return raw / 1e18 * self.close(day)
        sym = self.symbols.get(token)
        if sym is None:
            return None
        if sym in STABLE_SYMBOLS:
            return raw / 10 ** self.decimals[token]
        if sym == "WETH":
            return raw / 10 ** self.decimals[token] * self.close(day)
        return None

    def amount(self, token: str | None, raw: int) -> str:
        if token is None:
            return f"{Decimal(raw) / Decimal(10**18):f} ETH (native)"
        if token in self.symbols and token in self.decimals:
            return f"{Decimal(raw) / Decimal(10 ** self.decimals[token]):f} {self.symbols[token]}"
        return f"raw {raw}"


def load_pricer(chain: str) -> Pricer:
    from src import prices  # noqa: PLC0415  (analysis/ on sys.path below)
    csv = PRICE_DIR / "coinbase_eth_usd_daily.csv"
    if hashlib.sha256(csv.read_bytes()).hexdigest() != PRICE_SHA256:
        raise ValueError("the price snapshot is not the one pinned in Amendment 1")
    series, _ = prices.load_snapshot(PRICE_DIR)
    reg = json.loads((ANALYSIS / "config" / "tokens.json").read_text())["chains"][chain]
    dec = json.loads((ANALYSIS / "config" / "token_decimals.json").read_text())[chain]
    symbols = {k.lower(): str(v.get("symbol", "")).upper() for k, v in reg.items()}
    decimals = {}
    for k, v in dec.items():
        d = v.get("decimals") if isinstance(v, dict) else v
        if d is not None:
            decimals[k.lower()] = int(d)
    for t, s in symbols.items():
        if (s in STABLE_SYMBOLS or s == "WETH") and t not in decimals:
            raise ValueError(f"no decimals for {s} {t} on {chain}")
    return Pricer(symbols, decimals, series.usd)


# ----------------------------------------------------------------------------- selection
@dataclass
class View:
    """The rows one dossier shows, and the evidence the rules read."""
    item: dict
    family: list[str]                 # L first, then the other members sorted
    t_a: int
    tp: int
    window: pd.DataFrame              # V-family logs in the window
    outside: pd.DataFrame             # earliest row per member, direction side and class
    outside_counts: pd.DataFrame
    fam_logs: pd.DataFrame            # all V-family logs (with ids)
    other: pd.DataFrame               # V's other activity, capped
    other_more: int
    l_out: pd.DataFrame
    l_in_shown: pd.DataFrame
    l_in_rule: pd.DataFrame           # L's incoming logs up to the payment time (rules)
    payment_id: str


def _with_ids(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.sort_values(["block_number", "log_index"]).reset_index(drop=True)
    return df.assign(rid=[f"{prefix}{i + 1:04d}" for i in range(len(df))])


def family_of(v: str, l: str, vlogs: pd.DataFrame) -> list[str]:
    """L first, then V's other counterparties with L's key. V = L (a self pair, which the
    removed strata contain and Q2 answers yes for) is allowed when V has a log to itself."""
    other = np.where(vlogs["sender"] == v, vlogs["receiver"], vlogs["sender"])
    k = key(l)
    fam = sorted({x for x in set(other) if (x != v or x == l) and key(x) == k})
    if l not in fam:
        raise ValueError(f"family of ({v}, {l}) does not contain L")
    return [l] + [x for x in fam if x != l]


def outside_class(r, v: str, priced_usd: float | None, registry: bool) -> str:
    raw = int(r.value_hex, 16)
    if not registry:
        return "token outside the registry"
    if raw == 0:
        return "zero-value"
    if r.sender == v:
        return "value from V"
    if priced_usd is None:
        return "value to V, unpriced"
    return "value to V, $1 or more" if priced_usd >= R.DUST_USD else "value to V, below $1"


def select(item: dict, vlogs: pd.DataFrame, llogs: pd.DataFrame, pricer: Pricer) -> View:
    """vlogs: every log touching V; llogs: every log touching L (both ERC-20 width)."""
    v, l, tp = item["victim"], item["lookalike"], int(item["payment_ts"])
    fam = family_of(v, l, vlogs)
    fs = set(fam)
    cp = np.where(vlogs["sender"] == v, vlogs["receiver"], vlogs["sender"])
    fam_logs = _with_ids(vlogs[np.isin(cp, list(fs))], "T")
    vl = fam_logs[((fam_logs["sender"] == v) & (fam_logs["receiver"] == l))
                  | ((fam_logs["sender"] == l) & (fam_logs["receiver"] == v))]
    t_a = int(vl["ts"].min())
    lo, hi = t_a - WINDOW_S, tp + WINDOW_S
    inside = (fam_logs["ts"] >= lo) & (fam_logs["ts"] <= hi)
    window = fam_logs[inside]
    out = fam_logs[~inside].copy()
    if len(out):
        out["member"] = np.where(out["sender"] == v, out["receiver"], out["sender"])
        out["side"] = np.where(out["ts"] < lo, "before", "after")
        usd = [pricer.usd(t, int(h, 16), s) if g else None
               for t, h, s, g in zip(out["token"], out["value_hex"], out["ts"], out["is_registry"])]
        out["class"] = [outside_class(r, v, u, g) for r, u, g in
                        zip(out.itertuples(index=False), usd, out["is_registry"])]
        counts = out.groupby(["member", "side"]).size().rename("rows").reset_index()
        earliest = out.sort_values(["block_number", "log_index"]).groupby(
            ["member", "side", "class"], as_index=False).head(1)
    else:
        counts = pd.DataFrame(columns=["member", "side", "rows"])
        earliest = out.assign(member=[], side=[], **{"class": []})
    pay = fam_logs[(fam_logs["tx_hash"].str.lower() == item["payment_tx_hash"])
                   & (fam_logs["log_index"] == int(item["payment_log_index"]))]
    if len(pay) != 1:
        raise ValueError(f"payment row of {item['item']} not found ({len(pay)})")
    pay_key = (item["payment_tx_hash"], int(item["payment_log_index"]))

    ocp = np.where(vlogs["sender"] == v, vlogs["receiver"], vlogs["sender"])
    other = vlogs[~np.isin(ocp, list(fs)) & (vlogs["ts"] >= t_a - OTHER_S)
                  & (vlogs["ts"] <= tp + OTHER_S)]
    other = _with_ids(other, "A")
    more = max(0, len(other) - OTHER_CAP)
    other = other.head(OTHER_CAP)

    not_pay = ~((llogs["tx_hash"].str.lower() == pay_key[0]) & (llogs["log_index"] == pay_key[1]))
    l_out = _with_ids(llogs[(llogs["sender"] == l) & (llogs["ts"] >= tp)
                            & (llogs["ts"] <= tp + R.ONWARD_WINDOW_S) & not_pay], "O")
    inc = llogs[(llogs["receiver"] == l) & not_pay]
    inc = inc.sort_values(["block_number", "log_index"])
    val = inc[inc["is_registry"] & ~inc["is_zero"]]
    shown = [inc.head(1)]                                   # first incoming log of any kind
    before = val[val["ts"] < tp]
    if len(before):
        shown.append(before[before["ts"] == before["ts"].min()])
    shown.append(val[val["ts"] == tp])
    l_in_shown = _with_ids(pd.concat(shown).drop_duplicates(["tx_hash", "log_index"]), "F")
    return View(item=item, family=fam, t_a=t_a, tp=tp, window=window, outside=earliest,
                outside_counts=counts, fam_logs=fam_logs, other=other, other_more=more,
                l_out=l_out, l_in_shown=l_in_shown,
                l_in_rule=val[val["ts"] <= tp].merge(
                    l_in_shown[["tx_hash", "log_index", "rid"]], how="left",
                    on=["tx_hash", "log_index"]),
                payment_id=str(pay["rid"].iloc[0]))


def shown_hashes(view: View) -> set[str]:
    """Transactions whose signer and selector the dossier shows (or the rules need)."""
    frames = [view.window, view.outside, view.other, view.l_out, view.l_in_shown]
    return {h.lower() for f in frames if len(f) for h in f["tx_hash"]}


# ----------------------------------------------------------------------------- evidence
def log_row(r, rid: str, pricer: Pricer, txinfo: dict, need_signer: bool) -> R.Row:
    raw = int(r.value_hex, 16)
    tok = r.token.lower()
    reg = bool(r.is_registry)
    info = txinfo.get(r.tx_hash.lower())
    if info is None and need_signer:
        raise KeyError(f"transaction {r.tx_hash} missing")
    return R.Row(rid=rid, ts=int(r.ts), kind="log", sender=r.sender, receiver=r.receiver,
                 token=tok, registry=reg, raw=raw,
                 usd=pricer.usd(tok, raw, int(r.ts)) if reg else None,
                 signer=(info or {}).get("from", ""), selector=(info or {}).get("selector"),
                 block=int(r.block_number), index=int(r.log_index))


def native_frame(native: pd.DataFrame, v: str, l: str, family: list[str]) -> pd.DataFrame:
    fs = set(family)
    m = (((native["src"] == v) & native["dst"].isin(fs))
         | (native["src"].isin(fs) & (native["dst"] == v)))
    df = native[m].sort_values(["block_number", "transaction_index"]).reset_index(drop=True)
    return df.assign(rid=[f"N{i + 1:04d}" for i in range(len(df))])


def native_row(r, pricer: Pricer) -> R.Row:
    """A native-value transaction (columns of NATIVE_COLS plus rid) as rule evidence."""
    return R.Row(rid=r.rid, ts=int(r.ts), kind="native", sender=r.src, receiver=r.dst,
                 token=None, registry=False, raw=int(r.value),
                 usd=pricer.usd(None, int(r.value), int(r.ts)), signer=r.src,
                 block=int(r.block_number), index=int(r.transaction_index))


def evidence(view: View, native: pd.DataFrame, txinfo: dict, code: dict,
             pricer: Pricer, chain: str) -> tuple[R.Evidence, pd.DataFrame, pd.DataFrame]:
    """The rules' evidence for one item; also its native rows and L's native inflows."""
    v, l, tp = view.item["victim"], view.item["lookalike"], view.tp
    rows = []
    for r in view.fam_logs.itertuples(index=False):
        vl_pair = {r.sender, r.receiver} == {v, l}
        rows.append(log_row(r, r.rid, pricer, txinfo, need_signer=vl_pair and r.ts <= tp))
    nat = native_frame(native, v, l, view.family)
    rows += [native_row(r, pricer) for r in nat.itertuples(index=False)]
    payment = next(x for x in rows if x.rid == view.payment_id)
    l_out = [log_row(r, r.rid, pricer, txinfo, need_signer=False)
             for r in view.l_out.itertuples(index=False)]
    nin = native[(native["dst"] == l) & (native["ts"] <= tp)].sort_values(
        ["block_number", "transaction_index"]).reset_index(drop=True)
    nin = nin.assign(rid=[f"G{i + 1:04d}" for i in range(len(nin))])
    # rows the dossier does not show get identifiers that can never pass check_cited
    l_in = [log_row(r, r.rid if isinstance(r.rid, str) else f"F-unshown-{i}", pricer, txinfo,
                    False) for i, r in enumerate(view.l_in_rule.itertuples(index=False))]
    l_in += [native_row(r, pricer) for r in nin.itertuples(index=False)]
    ev = R.Evidence(chain=chain, v=v, l=l, family=frozenset(view.family), payment=payment,
                    rows=tuple(rows), l_out=tuple(l_out), l_in=tuple(l_in),
                    v_code=code.get(v), l_code=code.get(l))
    return ev, nat, nin


# ----------------------------------------------------------------------------- rendering
def _tag(a: str, view: View) -> str:
    v = view.item["victim"]
    if a == v:
        return f"V `{a}`"
    if a == view.family[0]:
        return f"L `{a}`"
    if a in view.family:
        return f"F{view.family.index(a)} `{a}`"
    return f"`{a}`"


def _code(c) -> str:
    return {True: "yes", False: "no", None: "unknown (lookup failed)"}[c]


def _usd(u) -> str:
    if u is None:
        return "unpriced"
    return f"${u:,.2f}" + (" (below $1)" if u < R.DUST_USD else "")


def _log_table(rows: list[R.Row], view: View, pricer: Pricer, hashes: dict,
               extra: dict | None = None) -> list[str]:
    head = "| id | time (UTC) | t - t_a (s) | from | to | token | amount | USD | tx | signer | selector |"
    if extra is not None:
        head = "| class " + head
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        tok = ("native ETH" if r.token is None else
               (f"{pricer.symbols[r.token]} `{r.token}`" if r.registry
                else f"not in registry `{r.token}`"))
        amt = pricer.amount(r.token, r.raw) if (r.registry or r.token is None) else f"raw {r.raw}"
        if r.raw == 0:
            amt = "0 (zero-value)"
        usd = ("zero-value" if r.raw == 0 else
               (_usd(r.usd) if (r.registry or r.token is None) else "not value"))
        cells = [r.rid, utc(r.ts), str(r.ts - view.t_a), _tag(r.sender, view),
                 _tag(r.receiver, view), tok, amt, usd, f"`{hashes.get(r.rid, '')}`",
                 _tag(r.signer, view) if r.signer else "(not fetched)", r.selector or ""]
        if extra is not None:
            cells = [extra.get(r.rid, "")] + cells
        out.append("| " + " | ".join(cells) + " |")
    return out


def render(view: View, ev: R.Evidence, nat: pd.DataFrame, nin: pd.DataFrame, pricer: Pricer,
           txinfo: dict) -> str:
    it = view.item
    by_id = {r.rid: r for r in ev.rows}
    hashes = {}
    for f in (view.fam_logs, view.other, view.l_out, view.l_in_shown):
        hashes.update(dict(zip(f["rid"], f["tx_hash"].str.lower())))
    hashes.update(dict(zip(nat["rid"], nat["hash"])))
    hashes.update(dict(zip(nin["rid"], nin["hash"])))
    k = key(view.family[0])
    L = [f"# {it['item']}", "",
         "## 1. Header", "",
         f"- Chain: {ev.chain}",
         f"- V: `{ev.v}` (contract code: {_code(ev.v_code)})",
         f"- L: `{ev.l}` (contract code: {_code(ev.l_code)})",
         f"- Displayed form of L: `0x{k[0]}...{k[1]}`",
         "- Family (every address of that form in a Transfer log with V, whole history): "
         + ", ".join(_tag(a, view) for a in view.family),
         f"- Anchor t_a (first Transfer log between V and L): {utc(view.t_a)} UTC", ""]
    p = by_id[view.payment_id]
    L += ["## 2. Payment under evaluation", ""] + _log_table([p], view, pricer, hashes) + [""]
    win = [by_id[r] for r in view.window["rid"]]
    L += [f"## 3. Timeline: V and the family, {utc(view.t_a - WINDOW_S)} to "
          f"{utc(view.tp + WINDOW_S)} UTC", ""] + _log_table(win, view, pricer, hashes) + [""]
    L += ["Outside the window, rows per family member:", ""]
    if len(view.outside_counts):
        L += ["| member | side | rows |", "|---|---|---|"]
        L += [f"| {_tag(m, view)} | {s} | {n} |" for m, s, n in
              view.outside_counts.itertuples(index=False)]
        L += ["", "Earliest row of each class outside the window:", ""]
        cls = dict(zip(view.outside["rid"], view.outside["class"] + ", " + view.outside["side"]))
        L += _log_table([by_id[r] for r in view.outside["rid"]], view, pricer, hashes, extra=cls)
    else:
        L += ["None."]
    L += ["", f"## 4. V's other activity, {utc(view.t_a - OTHER_S)} to {utc(view.tp + OTHER_S)} UTC",
          ""]
    oth = [log_row(r, r.rid, pricer, txinfo, False) for r in view.other.itertuples(index=False)]
    L += _log_table(oth, view, pricer, hashes) if oth else ["None."]
    if view.other_more:
        L += ["", f"{view.other_more} more rows not shown."]
    L += ["", "## 5. Native value between V and the family (whole history)", ""]
    nrows = [by_id[r] for r in nat["rid"]]
    L += _log_table(nrows, view, pricer, hashes) if nrows else ["None."]
    L += ["", "## 6. L as sender, from the payment to 7 days after it", ""]
    lo = {r.rid: r for r in ev.l_out}
    L += _log_table(list(lo.values()), view, pricer, hashes) if lo else ["None."]
    L += ["", "## 7. L's first funds", "",
          "First incoming Transfer log of L; L's earliest incoming value transfer before the "
          "payment and every one at that time; incoming value transfers at the payment's time:", ""]
    fin = [log_row(r, r.rid, pricer, txinfo, False) for r in view.l_in_shown.itertuples(index=False)]
    L += _log_table(fin, view, pricer, hashes) if fin else ["None."]
    L += ["", "Incoming native value of L up to the payment's time (first, the earliest time, and "
          "the payment's time):", ""]
    if len(nin):
        t0 = nin["ts"].min()
        keep = nin[(nin.index == 0) | (nin["ts"] == t0) | (nin["ts"] == view.tp)]
        L += _log_table([native_row(r, pricer) for r in keep.itertuples(index=False)],
                        view, pricer, hashes)
    else:
        L += ["None."]
    return "\n".join(L) + "\n"


def check_cited(answers: dict, text: str) -> None:
    shown = set(ROW_ID.findall(text))
    missing = R.cited_rows(answers) - shown
    if missing:
        raise ValueError(f"cited rows not in the dossier: {sorted(missing)}")


NAV_MIN_BYTES = 100 * 1024
NAV_HEAD = "## Navigation (this dossier is long)"
ADDR = re.compile(r"0x[0-9a-f]{40}")
HEADER_ADDR = re.compile(r"^- (V|L): `(0x[0-9a-f]{40})`", re.M)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def log_rows(text: str) -> list[tuple[str, str, str | None, str | None]]:
    """(section heading, row id, from address, to address) of every row of every log table.

    A log table is one whose header has the columns `id`, `from` and `to`, wherever the `id`
    column stands (the table of earliest rows outside the window has `class` first)."""
    out, sec, cols = [], None, None
    for ln in text.split("\n"):
        if ln.startswith("## "):
            sec, cols = ln[3:], None
            continue
        if not ln.startswith("|"):
            cols = None
            continue
        cells = _cells(ln)
        if cols is None:
            cols = {c: i for i, c in enumerate(cells)} if {"id", "from", "to"} <= set(cells) else {}
            continue
        if not cols or all(set(c) <= {"-"} for c in cells):
            continue
        f = ADDR.findall(cells[cols["from"]])
        t = ADDR.findall(cells[cols["to"]])
        out.append((sec, cells[cols["id"]], f[0] if f else None, t[0] if t else None))
    return out


def _rid_key(rid: str) -> tuple[str, int]:
    return rid[0], int(rid[1:])


def navigation_block(body: str) -> list[str]:
    """Amendment 3 (A3.3) as corrected by Amendment 6 (A6.3): the number of rows of every section
    and the identifiers of every row between V and L in any log table of the dossier (V -> V rows
    when V = L, as `wp2c_rules.between`). Facts of the dossier text only: no answer, and no row is
    marked as cited by a rule."""
    addr = dict(HEADER_ADDR.findall(body))
    v, l = addr["V"], addr["L"]
    counts = {ln[3:]: 0 for ln in body.split("\n") if ln.startswith("## ")}
    vl = set()
    for sec, rid, f, t in log_rows(body):
        counts[sec] += 1
        if ({f, t} == {v, l}) if v != l else (f == v and t == v):
            vl.add(rid)
    ids = sorted(vl, key=_rid_key)
    return [NAV_HEAD, "",
            "Rows per section: " + "; ".join(f"{k}: {n}" for k, n in counts.items()) + ".", "",
            f"Rows between V and L ({len(ids)}): " + (", ".join(ids) if ids else "none") + ".", ""]


def with_navigation(text: str, ev: R.Evidence | None = None) -> str:
    """A dossier over 100 KB gets the navigation block under its title (A3.3, A6.3)."""
    if len(text.encode()) <= NAV_MIN_BYTES:
        return text
    lines = text.split("\n")
    return "\n".join(lines[:2] + navigation_block(text) + lines[2:])


def strip_navigation(text: str) -> str:
    """The dossier without its navigation block (unchanged if it has none)."""
    lines = text.split("\n")
    if len(lines) < 3 or lines[2] != NAV_HEAD:
        return text
    end = lines.index("## 1. Header")
    return "\n".join(lines[:2] + lines[end:])


def renavigate(text: str) -> str:
    """The dossier with its navigation block rebuilt by A6.3; every other byte unchanged."""
    body = strip_navigation(text)
    new = with_navigation(body)
    if strip_navigation(new) != body:
        raise AssertionError("rebuilding the navigation block changed the dossier body")
    return new


def mechanical_record(item: str, a: dict) -> dict:
    out = {"item": item}
    for q in ("q1", "q2", "q3", "q4", "q5", "q6"):
        out[q] = a[q]
        out[f"{q}_rows"] = " ".join(a.get(f"{q}_rows", []))
    out.update({"verdict": a["verdict"], "routes": " ".join(a["routes"]),
                "lure_kind": a.get("lure_kind") or "", "q5_signals": " ".join(a["q5_signals"])})
    return out


# ----------------------------------------------------------------------------- I/O stages
def chain_items(chain: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(I.WORK / f, dtype=str) for f in ITEM_FILES], ignore_index=True)
    return df[df["chain"] == chain].reset_index(drop=True)


def cdir(chain: str) -> Path:
    d = I.WORK / chain
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index(logs: pd.DataFrame, addrs: set[str]) -> dict[str, np.ndarray]:
    out: dict[str, list] = {}
    for col in ("sender", "receiver"):
        for a, idx in logs.groupby(col).indices.items():
            if a in addrs:
                out.setdefault(a, []).append(idx)
    return {a: np.unique(np.concatenate(v)) for a, v in out.items()}


def stage_lscan(chain: str, workers: int) -> dict:
    import victim_families as vf
    from concurrent.futures import ProcessPoolExecutor
    ls = set(chain_items(chain)["lookalike"])
    legit = {"0x" + a for a in vf_registry(chain)}
    chunks = [c for c in sorted(corpus_glob(CORPUS, chain))
              if (c / "logs.parquet").exists() and (c / "_DONE").exists()]
    padded = {vf.TOPIC_PAD + a[2:] for a in ls}
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(vf._scan_chunk, [(str(c), padded, legit)
                                                         for c in chunks]), 1):
            if part is not None:
                parts.append(part)
            print(f"  {chain}: chunk {i}/{len(chunks)}", file=sys.stderr, flush=True)
    df = pd.concat(parts, ignore_index=True).sort_values(["block_number", "log_index"])
    df.to_parquet(cdir(chain) / "l_logs.parquet", index=False)
    return {"chain": chain, "lookalikes": len(ls), "l_logs": int(len(df))}


def vf_registry(chain: str) -> set[str]:
    import success_transactions as st
    return set(st.registry.load_token_registry(chain).legit_addresses)


def _views(chain: str, pricer: Pricer):
    items = chain_items(chain)
    vlogs = pq.read_table(victim_logs_file(chain)).to_pandas()
    llogs = pd.read_parquet(cdir(chain) / "l_logs.parquet")
    vi = _index(vlogs, set(items["victim"]))
    li = _index(llogs, set(items["lookalike"]))
    for it in items.to_dict("records"):
        if it["victim"] not in vi:
            raise ValueError(f"no logs for V of {it['item']}")
        yield select(it, vlogs.iloc[vi[it["victim"]]], llogs.iloc[li.get(it["lookalike"], [])],
                     pricer)


def stage_plan(chain: str) -> dict:
    pricer = load_pricer(chain)
    hashes = set()
    for view in _views(chain, pricer):
        hashes |= shown_hashes(view)
    (cdir(chain) / "tx_hashes.txt").write_text("\n".join(sorted(hashes)) + "\n")
    return {"chain": chain, "transactions": len(hashes)}


def _int_of(x) -> int:
    """A block number or timestamp as stored by the corpus (hex string or int) or HyperSync
    (int, hex string or big-endian bytes)."""
    if isinstance(x, (bytes, bytearray)):
        return int.from_bytes(bytes(x), "big")
    sx = str(x)
    return int(sx, 16) if sx.startswith("0x") else int(sx)


def _corpus_block_ts(chain: str, blocks: set[int]) -> dict[int, int]:
    """Timestamps the corpus holds; its block tables cover only blocks with logs."""
    import pyarrow as pa
    import pyarrow.compute as pc
    out = {}
    for c in sorted(corpus_glob(CORPUS, chain)):
        lo, hi = (int(x) for x in c.name.split("_")[1:3])
        want = [b for b in blocks if lo <= b < hi]
        if not want:
            continue
        t = pq.read_table(c / "blocks.parquet", columns=["number", "timestamp"])
        t = t.filter(pc.is_in(t.column("number"), value_set=pa.array(want, t.column("number").type)))
        for n, ts in zip(t.column("number").to_pylist(), t.column("timestamp").to_pylist()):
            out[int(n)] = _int_of(ts)
    return out


def _hypersync_block_ts(chain: str, hashes: list[str]) -> dict[int, int]:
    """Timestamps of the blocks holding the given transactions, from HyperSync block fields,
    paginated on next_block to the end of the range like fetch_hypersync_tx._collect."""
    import asyncio
    from src import fetch_hypersync_tx as ftx
    from hypersync import (BlockField, FieldSelection, Query, StreamConfig,
                           TransactionField as F)
    cl = ftx.make_client(chain)
    to_block = asyncio.run(cl.get_height()) + 1
    fs = FieldSelection(transaction=[F.HASH, F.BLOCK_NUMBER],
                        block=[BlockField.NUMBER, BlockField.TIMESTAMP])
    sels = ftx.hash_selections(hashes)

    async def collect() -> dict[int, int]:
        out, cursor, rounds = {}, 0, 0
        while cursor < to_block:
            res = await cl.collect_arrow(Query(from_block=cursor, to_block=to_block,
                                               transactions=list(sels), field_selection=fs),
                                         StreamConfig())
            rounds += 1
            b = getattr(res.data, "blocks", None)
            if b is not None and b.num_rows:
                for n, ts in zip(b.column("number").to_pylist(), b.column("timestamp").to_pylist()):
                    out[_int_of(n)] = _int_of(ts)
            nxt = res.next_block
            if nxt is None or nxt <= cursor:
                raise RuntimeError(f"HyperSync made no forward progress at block {cursor}")
            if rounds >= 100_000:
                raise RuntimeError("too many pagination rounds; refusing a partial result")
            cursor = nxt
        return out
    return asyncio.run(collect())


def _block_ts(chain: str, blocks: set[int], hashes: list[str]) -> tuple[dict[int, int], dict]:
    """Corpus timestamps, completed from HyperSync for blocks the corpus lacks. HyperSync is
    asked for every block of `hashes` and must agree with the corpus wherever both have one;
    any block left without a timestamp raises."""
    corpus = _corpus_block_ts(chain, blocks)
    hs = _hypersync_block_ts(chain, hashes) if hashes else {}
    both = set(corpus) & set(hs)
    differ = sorted(b for b in both if corpus[b] != hs[b])
    if differ:
        raise ValueError(f"{len(differ)} block timestamps differ between corpus and HyperSync, "
                         f"e.g. {differ[:3]}")
    out = {**{b: hs[b] for b in blocks if b in hs}, **corpus}
    missing = blocks - set(out)
    if missing:
        raise ValueError(f"{len(missing)} blocks without a timestamp, e.g. {sorted(missing)[:3]}")
    return out, {"blocks": len(blocks), "from_corpus": len(set(corpus) & blocks),
                 "from_hypersync_only": len(blocks - set(corpus)),
                 "checked_against_corpus": len(both & blocks)}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _cached_query(path: Path, inputs: dict, run: Callable[[], dict]) -> tuple:
    """Keep a HyperSync result once fetched: `path` (parquet) plus `path`.json with the digest of
    the query inputs and the query's coverage record. Reused only when the digest matches."""
    import pyarrow as pa
    meta_p = path.with_suffix(".json")
    d = _digest(inputs)
    if path.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("inputs_sha256") == d:
            return pq.read_table(path), meta
    res = run()
    table = res["table"] if res["table"].num_rows else pa.table({})
    meta = {"inputs_sha256": d, "field_coverage": res.get("field_coverage"),
            "coverage_by_attempt": res.get("coverage_by_attempt"), "rounds": res.get("rounds"),
            "to_block": res.get("to_block"),
            "fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    pq.write_table(table, path)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    return table, meta


def stage_tx(chain: str) -> dict:
    import success_transactions as st
    st.load_env_token()
    from src import fetch_hypersync_tx as ftx
    from hypersync import TransactionField as F, TransactionSelection
    hashes = [h for h in (cdir(chain) / "tx_hashes.txt").read_text().split() if h]
    fields = [F.HASH, F.BLOCK_NUMBER, F.TRANSACTION_INDEX, F.FROM, F.TO, F.SIGHASH, F.STATUS,
              F.VALUE]
    txs, tmeta = _cached_query(
        cdir(chain) / "txs.parquet", {"query": "tx by hash", "hashes": sorted(hashes)},
        lambda: ftx.query_transactions_verified(chain, ftx.hash_selections(hashes),
                                                require_fields=["from"], fields=fields))
    s = st.tx_summary(chain, hashes, txs, tmeta.get("field_coverage"), tmeta.get("rounds"))
    if s["missing"]:
        raise ValueError(f"{chain}: transactions missing: {s}")

    items = chain_items(chain)
    vlogs = pq.read_table(victim_logs_file(chain)).to_pandas()
    vs = sorted(set(items["victim"]))
    vi = _index(vlogs, set(vs))
    fams = set()
    for v, l in zip(items["victim"], items["lookalike"]):
        fams |= set(family_of(v, l, vlogs.iloc[vi[v]]))
    fams = sorted(fams)
    ls = sorted(set(items["lookalike"]))
    sels = []
    for vc in ftx.chunked(vs, 5_000):
        for fc in ftx.chunked(fams, 5_000):
            sels.append(TransactionSelection(from_=list(vc), to=list(fc)))
            sels.append(TransactionSelection(from_=list(fc), to=list(vc)))
    sels += [TransactionSelection(to=list(c)) for c in ftx.chunked(ls, 5_000)]
    raw, nmeta = _cached_query(
        cdir(chain) / "native_raw.parquet",
        {"query": "native value", "victims": vs, "families": fams, "lookalikes": ls},
        lambda: ftx.query_transactions_verified(chain, sels, require_fields=["from"],
                                                fields=fields))
    t = raw.to_pandas() if raw.num_rows else pd.DataFrame()
    bmeta = {}
    if len(t):
        t["src"] = [st.hex_of(x) for x in t["from"]]
        t["dst"] = [st.hex_of(x) if x is not None else "" for x in t["to"]]
        t["hash"] = [st.hex_of(x) for x in t["hash"]]
        t["value"] = [int(st.hex_of(x), 16) if x not in (None, b"", "") else 0 for x in t["value"]]
        t["status"] = [_int_of(x) for x in t["status"]]
        t = t[(t["value"] > 0) & (t["status"] == 1)].copy()
        t["block_number"] = t["block_number"].astype("int64")
        t["transaction_index"] = t["transaction_index"].astype("int64")
        bts, bmeta = _block_ts(chain, set(int(b) for b in t["block_number"]),
                               sorted(set(t["hash"])))
        t["ts"] = t["block_number"].map(bts).astype("int64")
        t["value"] = t["value"].astype(str)
        t = t[NATIVE_COLS]
    else:
        t = pd.DataFrame(columns=NATIVE_COLS)
    t.to_parquet(cdir(chain) / "native.parquet", index=False)
    return {**s, "native_raw_rows": int(raw.num_rows), "native_rows": int(len(t)),
            "native_coverage": nmeta.get("field_coverage"), "block_times": bmeta}


def stage_code(chain: str) -> dict:
    from src import codemeta
    items = chain_items(chain)
    addrs = sorted(set(items["victim"]) | set(items["lookalike"]))
    rec = codemeta.fetch_code(addrs, chain, use_cache=False)
    out = {a: (None if codemeta.RPC_ERROR in r else (not r.get("empty"))) for a, r in rec.items()}
    (cdir(chain) / "code.json").write_text(json.dumps(
        {"queried": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "code": out}, indent=1) + "\n")
    return {"chain": chain, "addresses": len(addrs), "unknown": sum(v is None for v in out.values()),
            "with_code": sum(v is True for v in out.values())}


def _txinfo(chain: str) -> dict:
    import success_transactions as st
    t = pq.read_table(cdir(chain) / "txs.parquet").to_pandas()
    return {st.hex_of(h): {"from": st.hex_of(f),
                           "selector": st.hex_of(s) if s is not None else None}
            for h, f, s in zip(t["hash"], t["from"], t["sighash"])}


def corpus_end_block(chain: str) -> int:
    """Last block of the chain's corpus (chunk names give [start, end) ranges). Every log of a
    dossier comes from the corpus, so native value is cut at the same block."""
    ends = [int(c.name.split("_")[2]) for c in corpus_glob(CORPUS, chain)]
    if not ends:
        raise FileNotFoundError(f"no corpus chunks for {chain}")
    return max(ends) - 1


def cut_native(native: pd.DataFrame, last_block: int) -> tuple[pd.DataFrame, int]:
    """Native rows up to the corpus's last block, and the number cut."""
    keep = native["block_number"] <= last_block
    return native[keep].reset_index(drop=True), int((~keep).sum())


def stage_build(chain: str) -> dict:
    pricer = load_pricer(chain)
    txinfo = _txinfo(chain)
    last_block = corpus_end_block(chain)
    native, cut = cut_native(pd.read_parquet(cdir(chain) / "native.parquet"), last_block)
    native["value"] = native["value"].map(int)
    code = json.loads((cdir(chain) / "code.json").read_text())["code"]
    ddir = I.WORK / "dossiers"
    ddir.mkdir(parents=True, exist_ok=True)
    recs, texts = [], {}
    for view in _views(chain, pricer):       # render and check every item before writing any
        ev, nat, nin = evidence(view, native, txinfo, code, pricer, chain)
        a = R.answers(ev)
        body = render(view, ev, nat, nin, pricer, txinfo)
        check_cited(a, body)                 # on the rows themselves, before the index is added
        text = with_navigation(body, ev)
        texts[f"{view.item['item']}.md"] = text
        rec = mechanical_record(view.item["item"], a)
        rec["verdict_frozen"] = R.answers(ev, frozen=True)["verdict"]
        recs.append(rec)
    clash = [n for n in texts if (ddir / n).exists()]
    if clash:
        raise FileExistsError(f"{len(clash)} dossiers exist, e.g. {clash[0]}: written once")
    digests = {}
    for name, text in texts.items():
        (ddir / name).write_text(text)
        digests[name] = hashlib.sha256(text.encode()).hexdigest()
    pd.DataFrame(recs).to_csv(cdir(chain) / "mechanical.csv", index=False)
    man = json.loads(I.MANIFEST.read_text()) if I.MANIFEST.exists() else {}
    man.setdefault(MANIFEST_KEY, {})[chain] = {
        "count": len(digests), "sha256_of_digest_list": hashlib.sha256(
            json.dumps(digests, sort_keys=True).encode()).hexdigest(),
        "mechanical_sha256": I.sha256(cdir(chain) / "mechanical.csv"),
        "corpus_end_block": last_block, "native_rows_after_corpus_end_cut": cut}
    I.MANIFEST.write_text(json.dumps(man, indent=2) + "\n")
    (cdir(chain) / "dossier_digests.json").write_text(json.dumps(digests, indent=1) + "\n")
    return {"chain": chain, "dossiers": len(digests), "corpus_end_block": last_block,
            "native_rows_cut": cut}


def main() -> None:
    sys.path.insert(0, str(ANALYSIS))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["lscan", "plan", "tx", "code", "build"])
    ap.add_argument("chain", choices=list(I.CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    I.require_anchored()
    if not (I.WORK / "items.csv").exists():
        raise FileNotFoundError("draw the items first (wp2c_items.py draw)")
    fn = {"lscan": lambda: stage_lscan(a.chain, min(a.workers, 12)),
          "plan": lambda: stage_plan(a.chain), "tx": lambda: stage_tx(a.chain),
          "code": lambda: stage_code(a.chain), "build": lambda: stage_build(a.chain)}[a.stage]
    print(json.dumps(fn(), indent=2))


if __name__ == "__main__":
    main()
