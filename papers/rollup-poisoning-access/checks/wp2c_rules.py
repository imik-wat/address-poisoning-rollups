"""Mechanical answers to the WP2c questions (docs/WP2C_PROTOCOL.md, section 5 and Amendment 1).

Purpose
-------
Amendment 1 lets a script apply the verdict rule of section 5 to the evidence of section 4, so that
people read only the items the rules cannot decide plus an audit sample. This module is that
script's logic: pure functions from one item's evidence to the answers Q1 to Q6 (each "yes", "no"
or "unclear"), the rows each answer rests on, the verdict (P / N / U) and the routes that send an
item to people (r1 to r4 of A1.3). It does no I/O; `wp2c_dossier.py` builds the evidence and
renders the dossier, and a test checks that every row an answer cites is shown in the dossier.

Definitions (Amendment 1, A1.1 and A1.2)
---------------------------------------
- A *value transfer* is a Transfer log of a registry token with a non-zero amount, or a
  transaction with non-zero native value. A log of a token outside the registry never counts as
  value.
- A row is *priced* when `usd` is not None (registry stablecoins, WETH, native value); a registry
  token that is neither is *unpriced* (`usd` None with `registry` True).
- "Before" a reference time t means ts < t; a row with ts == t (other than the payment itself) is
  a *tie*. A tie that would turn an answer into "yes" makes it "unclear".

Inputs: an `Evidence` per item. Outputs: `answers(e)` -> dict. Complexity: linear in the rows.
Failure modes: raises on a payment without a signer and on rows that name neither V nor L where
the rule needs them; never returns a partial answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

YES, NO, UNCLEAR = "yes", "no", "unclear"
ANSWERS = (YES, NO, UNCLEAR)
VERDICTS = ("P", "N", "U")
DUST_USD = 1.0
REFUND_WINDOW_S = 30 * 86_400     # Q5(a)
ONWARD_WINDOW_S = 7 * 86_400      # Q5(b)


@dataclass(frozen=True)
class Row:
    """One piece of evidence: a Transfer log or a native-value transaction.

    rid: identifier shown in the dossier; kind: "log" or "native"; token: None for native;
    raw: amount in the token's smallest unit (wei for native); usd: priced value or None;
    signer: the transaction's `from`; selector: the method selector or None.
    """
    rid: str
    ts: int
    kind: str
    sender: str
    receiver: str
    token: str | None
    registry: bool
    raw: int
    usd: float | None
    signer: str
    selector: str | None = None
    block: int = 0
    index: int = 0


@dataclass(frozen=True)
class Evidence:
    """Everything the rules read for one item.

    rows: every log and native transaction between V and a family member (L included), whole
    history. l_out: L's outgoing logs (any counterparty) in the 7 days after the payment.
    l_in: L's incoming value transfers (logs and native) up to and including the payment's time.
    v_code / l_code: True, False, or None when the lookup gave no definite answer.
    """
    chain: str
    v: str
    l: str
    family: frozenset[str]
    payment: Row | None
    rows: tuple[Row, ...]
    l_out: tuple[Row, ...] = ()
    l_in: tuple[Row, ...] = ()
    v_code: bool | None = False
    l_code: bool | None = False
    notes: tuple[str, ...] = field(default_factory=tuple)


# ----------------------------------------------------------------------------- predicates
def is_value(r: Row) -> bool:
    if r.kind == "native":
        return r.raw > 0
    return r.registry and r.raw > 0


def is_priced(r: Row) -> bool:
    return r.usd is not None


def tri(strict: bool, tie: bool) -> str:
    """yes if the condition holds strictly before, unclear if only a tie would make it hold."""
    return YES if strict else (UNCLEAR if tie else NO)


def between(r: Row, a: str, b: str) -> bool:
    return {r.sender, r.receiver} == {a, b} if a != b else (r.sender == a and r.receiver == a)


def _split(rows, t: int, payment: Row | None):
    """Rows strictly before t, and rows tied with t (the payment itself excluded)."""
    before = [r for r in rows if r.ts < t]
    ties = [r for r in rows if r.ts == t and r != payment]
    return before, ties


# ----------------------------------------------------------------------------- questions
def q1(e: Evidence) -> tuple[str, list[str]]:
    p = e.payment
    ok = (p is not None and p.kind == "log" and p.registry and p.raw > 0
          and p.sender == e.v and p.receiver == e.l)
    return (YES if ok else NO), ([p.rid] if p is not None else [])


def _native_counts(r: Row, v: str, frozen: bool) -> bool:
    """Native value as a relationship (Q2, Q4). Amendment 3: from V at any amount, to V only
    priced at $1 or more (below $1 it is dust, as for tokens, and from L a Q3 lure). The frozen
    text (`frozen=True`) counted any non-zero native value in either direction."""
    if r.raw <= 0:
        return False
    if frozen or r.sender == v:
        return True
    return is_priced(r) and r.usd >= DUST_USD


def _q2_cond(r: Row, v: str, l: str, frozen: bool = False) -> bool:
    if not between(r, v, l):
        return False
    if r.kind == "native":
        return _native_counts(r, v, frozen)
    if not is_value(r):
        return False
    if r.sender == v and r.receiver == l:
        return True
    return is_priced(r) and r.usd >= DUST_USD


def _lv_unpriced(r: Row, v: str, l: str) -> bool:
    return (r.kind == "log" and r.sender == l and r.receiver == v and is_value(r)
            and not is_priced(r))


def q2(e: Evidence, frozen: bool = False) -> tuple[str, list[str]]:
    if e.v == e.l:
        return YES, []
    t = e.payment.ts
    before, ties = _split(e.rows, t, e.payment)
    hit = [r.rid for r in before if _q2_cond(r, e.v, e.l, frozen)]
    if hit:
        return YES, hit
    tie = [r.rid for r in ties if _q2_cond(r, e.v, e.l, frozen)]
    unp = [r.rid for r in before if _lv_unpriced(r, e.v, e.l)]
    if tie or unp:
        return UNCLEAR, tie + unp
    return NO, []


def lure_kind(r: Row, v: str, l: str) -> str | None:
    """The kind of lure a row is (A1.2, Q3), or None."""
    if not between(r, v, l) or v == l:
        return None
    if r.kind == "log" and r.raw == 0 and r.signer != v:
        return "zero_value_not_signed_by_victim"
    if r.kind == "log" and not r.registry and r.signer != v:
        return "token_outside_registry_not_signed_by_victim"
    if (r.sender == l and r.receiver == v and is_value(r) and is_priced(r)
            and r.usd < DUST_USD):
        return "dust_from_lookalike"
    return None


def q3(e: Evidence) -> tuple[str, list[str], int | None, str | None]:
    """Answer, cited rows, time and kind of the first lure."""
    t = e.payment.ts
    before, ties = _split(e.rows, t, e.payment)
    lures = sorted((r for r in before if lure_kind(r, e.v, e.l)),
                   key=lambda r: (r.ts, r.block, r.index))
    if lures:
        first = lures[0]
        return YES, [first.rid], first.ts, lure_kind(first, e.v, e.l)
    tie = [r.rid for r in ties if lure_kind(r, e.v, e.l)]
    return (UNCLEAR, tie, None, None) if tie else (NO, [], None, None)


def _q4_cond(r: Row, v: str, x: str, frozen: bool = False) -> bool:
    if not between(r, v, x):
        return False
    if r.kind == "native":
        return _native_counts(r, v, frozen)
    if not is_value(r):
        return False
    if r.sender == v:
        return True
    return is_priced(r) and r.usd >= DUST_USD


def q4(e: Evidence, q3_answer: str, first_lure_ts: int | None,
       frozen: bool = False) -> tuple[str, list[str]]:
    if q3_answer == NO:
        return NO, []
    if q3_answer == UNCLEAR or first_lure_ts is None:
        return UNCLEAR, []
    others = [x for x in e.family if x != e.l and x != e.v]
    rows = [r for r in e.rows if any(between(r, e.v, x) for x in others)]
    before = [r for r in rows if r.ts < first_lure_ts]
    ties = [r for r in rows if r.ts == first_lure_ts]
    hit = sorted((r for r in before if any(_q4_cond(r, e.v, x, frozen) for x in others)),
                 key=lambda r: (r.ts, r.block, r.index))
    if hit:
        return YES, [hit[0].rid]
    tie = [r.rid for r in ties if any(_q4_cond(r, e.v, x, frozen) for x in others)]
    unp = [r.rid for r in before if r.kind == "log" and r.receiver == e.v
           and r.sender in others and is_value(r) and not is_priced(r)]
    if tie or unp:
        return UNCLEAR, tie + unp
    return NO, []


def _sum_raw(rows) -> int:
    return sum(r.raw for r in rows)


def q5(e: Evidence) -> tuple[str, list[str], list[str]]:
    """Answer, cited rows, and which of the signals a, b, c hold (or are unclear)."""
    p = e.payment
    t, tok, pay = p.ts, p.token, p.raw   # 2 * sum >= pay  <=>  sum is at least half of it
    signals, cited, unclear = [], [], []

    # (a) L returns at least half of the payment to V in the same token within 30 days
    back = [r for r in e.rows if r.kind == "log" and r.sender == e.l and r.receiver == e.v
            and r.token == tok and is_value(r)]
    a_strict = [r for r in back if t < r.ts <= t + REFUND_WINDOW_S]
    a_tie = [r for r in back if r.ts == t and r != p]
    if a_strict and 2 * _sum_raw(a_strict) >= pay:
        signals.append("a"); cited += [r.rid for r in a_strict]
    elif a_tie and 2 * _sum_raw(a_strict + a_tie) >= pay:
        unclear.append("a"); cited += [r.rid for r in a_strict + a_tie]

    # (b) L sends at least half of it to family members (X != L) in the same token within 7 days
    fam = {x for x in e.family if x != e.l}
    onward = [r for r in e.l_out if r.kind == "log" and r.sender == e.l and r.receiver in fam
              and r.token == tok and is_value(r)]
    b_strict = [r for r in onward if t < r.ts <= t + ONWARD_WINDOW_S]
    b_tie = [r for r in onward if r.ts == t]
    if b_strict and 2 * _sum_raw(b_strict) >= pay:
        signals.append("b"); cited += [r.rid for r in b_strict]
    elif b_tie and 2 * _sum_raw(b_strict + b_tie) >= pay:
        unclear.append("b"); cited += [r.rid for r in b_strict + b_tie]

    # (c) L's first incoming value transfer before the payment came from V or a family member
    src = {e.v} | fam
    inflow = [r for r in e.l_in if r.receiver == e.l and is_value(r) and r != p]
    before = [r for r in inflow if r.ts < t]
    if before:
        t0 = min(r.ts for r in before)
        first = [r for r in before if r.ts == t0]
        from_src = [r for r in first if r.sender in src]
        if from_src and len(from_src) == len(first):
            signals.append("c"); cited += [r.rid for r in first]
        elif from_src:
            unclear.append("c"); cited += [r.rid for r in first]
    else:
        tie = [r for r in inflow if r.ts == t and r.sender in src]
        if tie:
            unclear.append("c"); cited += [r.rid for r in tie]

    if signals:
        return YES, cited, signals
    if unclear:
        return UNCLEAR, cited, [s + "?" for s in unclear]
    return NO, [], []


def q6(e: Evidence) -> str:
    """'no' only if neither V nor L holds code; otherwise people answer it (route r1)."""
    return NO if (e.v_code is False and e.l_code is False) else UNCLEAR


def verdict(q1a: str, q2a: str, q3a: str, q4a: str, q5a: str, q6a: str) -> str:
    """The rule of section 5, applied in its order."""
    for a in (q1a, q2a, q3a, q4a, q5a, q6a):
        if a not in ANSWERS:
            raise ValueError(f"answer {a!r} is not one of {ANSWERS}")
    if YES in (q2a, q5a, q6a):
        return "N"
    if q1a == YES and q3a == YES and q4a == YES and (q2a, q5a, q6a) == (NO, NO, NO):
        return "P"
    return "U"


def answers(e: Evidence, frozen: bool = False) -> dict:
    """All mechanical answers, cited rows, verdict and routes of one item. `frozen=True` applies
    Q2 and Q4 as frozen before Amendment 3 (kept for the sensitivity of A3.2)."""
    if e.payment is not None and not e.payment.signer:
        raise ValueError(f"payment of ({e.v}, {e.l}) has no signer")
    a1, c1 = q1(e)
    if e.payment is None:
        return {"q1": NO, "q1_rows": c1, "q2": UNCLEAR, "q3": UNCLEAR, "q4": UNCLEAR,
                "q5": UNCLEAR, "q6": q6(e), "verdict": "U", "routes": ["r2", "r3"],
                "lure_kind": None, "q5_signals": []}
    a2, c2 = q2(e, frozen)
    a3, c3, lure_ts, kind = q3(e)
    a4, c4 = q4(e, a3, lure_ts, frozen)
    a5, c5, sig = q5(e)
    a6 = q6(e)
    routes = []
    if e.v_code is not False or e.l_code is not False:
        routes.append("r1")
    if UNCLEAR in (a1, a2, a3, a4, a5):
        routes.append("r2")
    if a1 == NO:
        routes.append("r3")
    if e.payment.signer != e.v:
        routes.append("r4")
    return {"q1": a1, "q1_rows": c1, "q2": a2, "q2_rows": c2, "q3": a3, "q3_rows": c3,
            "q4": a4, "q4_rows": c4, "q5": a5, "q5_rows": c5, "q6": a6,
            "verdict": verdict(a1, a2, a3, a4, a5, a6), "routes": routes,
            "lure_kind": kind, "first_lure_ts": lure_ts, "q5_signals": sig}


def cited_rows(a: dict) -> set[str]:
    """Every row identifier an answer rests on (for the dossier-completeness test)."""
    out: set[str] = set()
    for k, v in a.items():
        if k.endswith("_rows"):
            out |= set(v)
    return out
