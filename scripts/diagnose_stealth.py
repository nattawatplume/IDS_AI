"""M9: which real train pumps only rule 100102 catches. TRAIN range only.

Read-only diagnosis (`docs/superpowers/specs/2026-11-29-m9-stealth-lost-pumps-design.md`). Accept,
test and SEMI-SYN are never read; detection, configs and config hashes do not change.

Stack: the M8 base (`m8_cfg`, `m8_detectors`): rules rev 1 + sell-side rules, stat.robust_z,
stat.cusum, ai.iforest under shift 1 (`M3_FUSION`), plus the M3 naming rules, so "correct" means
what the eval means. The split, the iforest fit on train-normal, the calibration on `cal_normal`
and tau at `--budget` (2) are `diagnose_market.fit_stack`. Every detector of every variant is
scored once; each variant (`m8_variant_detectors`: base, stealth_attr, stealth_act) then gets its
own Chief, calibration and tau on `cal_normal` at the same budget (`diagnose_market.refit`), as
the M8 eval does. One fused train frame is held at a time.

Sets (train):
- DET_base: train REAL pumps with a base episode in their match window (first matched episode).
- LOST_v: DET_base pumps with no episode under variant v; KEPT_v = DET_base - LOST_v.
- FA102: base FA episodes on train-normal days (`unmatched_onsets`) whose peak-F row has its
  smallest p on the rule layer, from rule 100102 (M7's "rule layer" driver, `Rows.rule`).
- FA102_gone_v: the FA102 episodes that no variant-v episode on a train-normal day overlaps.

Lost reason per pump (F_v = highest variant-v F in the label's match window):
- (a) F_v < tau_base: with variant v's layers (without rule 100102 rev 1; for stealth_act F_v
  includes rev 3) nothing in the window reaches even the base tau (100102 rev 1 was the only
  layer that carried it over tau);
- (b) tau_base <= F_v < tau_v: the other layers still clear the base tau, the refit tau rose;
- (c) other (F_v >= tau_v, or no rows in the window).

AUC = P(a > b) + 0.5 P(a = b) on finite values (descriptive; n beside each; flag at >= 0.70 or
<= 0.30; never a significance claim). p and F are statistical anomaly scores, never
probabilities. Nothing is written under `data/`; the DuckDB is copied to a temp dir and only read.

    uv run python scripts/diagnose_stealth.py --out <scratch>/m9_diag.json
"""

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from diagnose_fa import (
    FEATURES,
    HOUR_US,
    KEEP,
    LAYERS,
    MIN_US,
    S_US,
    Rows,
    auc_table,
    day_vols,
    fa_day,
    first_matches,
    med_iqr,
    overlaps,
    pct_rank,
    profile,
    record,
    shares,
    unique_rows,
)
from diagnose_market import fit_stack, on_db_copy, refit

from idsai.config import load_settings
from idsai.detection.registry import stealth_rev3_signature
from idsai.detection.rules import STEALTH_SID, load_signatures
from idsai.eval.experiments import (
    M3_FUSION,
    M8_VARIANTS,
    _episodes,
    _normal_rows,
    _unmatched,
    m8_cfg,
    m8_detectors,
    m8_variant_detectors,
)
from idsai.eval.metrics import match_events, unmatched_onsets
from idsai.eval.splits import day_of_us

SID = str(STEALTH_SID)
RULE_COL = f"p__rule.{STEALTH_SID}"
VARIANTS = tuple(v for v in M8_VARIANTS if M8_VARIANTS[v] is not None)  # stealth_attr, stealth_act
AUC_FLAG = 0.20  # |AUC - 0.5| >= 0.20, i.e. AUC >= 0.70 or <= 0.30
REASONS = ("a", "b", "c")
SOURCES = ("sapienza", "hu", "hu+sapienza")
TOP_SYMBOLS = 5


def rule_inputs() -> list[str]:
    """Input features of rule 100102 rev 1 (`signatures.yaml`) and rev 3 (`signatures_r3.yaml`)."""
    (rev1,) = [s for s in load_signatures() if s.sid == STEALTH_SID]
    feats = [c.feature for c in (*rev1.conditions, *stealth_rev3_signature().conditions)]
    return list(dict.fromkeys(feats))


# ------------------------------------------------------------------ pure helpers
def split_lost(det: list, matched_v: dict) -> tuple[list, list]:
    """`(lost, kept)` of the base-detected label ids `det` given variant v's first matches
    (`first_matches`: None = no matched episode)."""
    lost = [lid for lid in det if matched_v.get(lid) is None]
    kept = [lid for lid in det if matched_v.get(lid) is not None]
    return lost, kept


def fa102_indices(recs: list[dict], sid: str = SID) -> list[int]:
    """Indices of the FA records whose peak-row smallest p is rule `sid` (`min_p_detector`)."""
    return [k for k, r in enumerate(recs) if r.get("min_p_detector") == f"rules:{sid}"]


def gone_indices(ix: list[int], recs: list[dict], alerts: list) -> list[int]:
    """Of `recs[k]` for k in `ix`, those whose `(symbol, window)` no alert in `alerts` (objects
    with `.symbol` and `.window`) overlaps."""
    win: dict[str, list] = {}
    for al in alerts:
        win.setdefault(al.symbol, []).append(al.window)
    return [k for k in ix if not overlaps(win, recs[k]["symbol"], *recs[k]["window"])]


def lost_reason(f_v: float | None, tau_base: float, tau_v: float) -> str:
    """(a) `f_v < tau_base`, (b) `tau_base <= f_v < tau_v`, (c) anything else (module docstring)."""
    if f_v is None or not math.isfinite(f_v) or f_v >= tau_v:
        return "c"
    return "a" if f_v < tau_base else "b"


def ratio(x: float | None, tau: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x / tau)


def any_in(flags: np.ndarray, rows: Rows, symbol: str, lo_us: int, hi_us: int) -> bool:
    """Whether `flags` is true on a row of `symbol` with `t_end_us` in `[lo, hi]`."""
    a, b = rows.span.get(symbol, (0, 0))
    i = a + np.searchsorted(rows.t[a:b], lo_us, side="left")
    j = a + np.searchsorted(rows.t[a:b], hi_us, side="right")
    return bool(flags[i:j].any())


def min_p_detector(rows: Rows, i: int | None) -> str | None:
    """`layer` (or `rules:<sid>`) with the smallest p at row `i` (ties: Chief order); None when
    every p is 1."""
    if i is None or not rows.F[i] > 0:
        return None
    layer = LAYERS[int(np.argmin(rows.p[i]))]
    return f"rules:{rows.rule[i]}" if layer == "rules" else layer


def context(recs: list[dict]) -> dict:
    """Symbols (top 5, distinct, top share) and pump source shares of a set."""
    sym = Counter(r["symbol"] for r in recs)
    top = sorted(sym.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_SYMBOLS]
    n = len(recs)
    return {
        "n_symbols": len(sym),
        "top_symbols": [{"symbol": s, "n": k} for s, k in top],
        "top_symbol_share": (top[0][1] / n) if top else None,
        "source": shares([r.get("source") for r in recs], SOURCES) if n else {},
    }


def flagged(table: dict) -> list[dict]:
    return [{"feature": f, **x} for f, x in table.items() if x["flag"]]


# ------------------------------------------------------------------ one variant
def episodes_of(chief, fused, tau: float, fa_days: list) -> tuple[list, list]:
    """`(every, normal)` episodes of a fused train frame."""
    return _episodes(chief, fused, tau), _episodes(chief, _normal_rows(fused, fa_days), tau)


def variant_view(st, rows: Rows, dets: list, naming: list, budget: float):
    """Refit a variant; returns `(chief, tau, rows_v, every, normal, fired_rev3)` and drops its
    fused frame (`rows_v` has no feature columns)."""
    chief, tau, fused = refit(st, dets, naming, budget)
    rows_v = Rows(SimpleNamespace(fused=fused, chief=chief, ai=st.ai), with_features=False)
    assert np.array_equal(rows_v.t, rows.t), "variant rows differ from base rows"
    rev3 = [d for d in chief.fused_detectors if d.layer == "rule" and d.name != f"rule.{SID}"]
    rev3 = [d for d in rev3 if getattr(d, "signature_id", None) == STEALTH_SID]
    fired = None
    if rev3:
        col = f"p__{rev3[0].name}"
        fired = fused.select("symbol", "t_end_us", col).sort(["symbol", "t_end_us"])[col]
        fired = fired.to_numpy() < 1.0
    every, normal = episodes_of(chief, fused, tau, st.train.fa_days)
    del fused
    return chief, tau, rows_v, every, normal, fired


# ------------------------------------------------------------------ run
def run(cfg, store, budget: float, seed: int) -> dict:
    inputs = rule_inputs()
    missing = [f for f in (*inputs, "z_n_trades_60") if f not in FEATURES]
    assert not missing, f"features missing from the M7 list: {missing}"
    live, rev3, naming, stealth_naming = m8_detectors(cfg, seed)
    views = {v: m8_variant_detectors(live, rev3, naming, stealth_naming, v) for v in M8_VARIANTS}
    dets_b, naming_b = views["base"]
    st = fit_stack(
        cfg,
        store,
        budget,
        seed,
        keep=KEEP,
        work_cfg=m8_cfg(cfg),
        dets=dets_b,
        extra=(rev3, stealth_naming),
        ai=M3_FUSION,
        naming=naming_b,
    )
    chief, tau, train = st.chief, st.tau, st.train
    b_s, a_s = cfg.eval.before_s, cfg.eval.after_s
    before, after = int(b_s * S_US), int(a_s * S_US)
    labels = train.labels
    lab = {
        r[0]: r
        for r in labels.select("label_id", "symbol", "t_start_us", "t_end_us", "source").iter_rows()
    }

    rows = Rows(st)
    f102 = st.fused.select("symbol", "t_end_us", RULE_COL).sort(["symbol", "t_end_us"])
    fired102 = f102[RULE_COL].to_numpy() < 1.0
    del f102
    every, normal = episodes_of(chief, st.fused, tau, train.fa_days)
    st.fused = None  # one fused frame at a time
    gc.collect()
    print(f"base tau {tau:.3f}: {len(every)} episodes", flush=True)

    t0 = time.time()
    vols = day_vols(store, train.days)
    print(f"day vols {len(vols)} in {time.time() - t0:.0f} s", flush=True)
    normal_keys = [(sd.symbol, sd.day) for sd in train.fa_days]
    ref = np.array([vols[k] for k in normal_keys], dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    listed: dict[str, list] = {}
    for s, d in sorted(normal_keys):
        listed.setdefault(s, []).append(d)

    # base FA and FA102
    fa_on = unmatched_onsets(normal, labels, b_s, a_s)
    fa_alerts = _unmatched(normal, fa_on)
    fa_recs, rule_min_p = [], Counter()
    for al in fa_alerts:
        f0, f1 = al.window
        pk = rows.peak(al.symbol, f0, f1)
        rec = record(
            rows,
            al.symbol,
            f0,
            pk,
            rows.at(al.symbol, f0),
            (f1 - f0) / MIN_US,
            pct_rank(vols.get(fa_day(al.symbol, f0, listed), float("nan")), ref),
        )
        rec["window"] = (int(f0), int(f1))
        rec["min_p_detector"] = d = min_p_detector(rows, pk)
        fa_recs.append(rec)
        if d is not None and d.startswith("rules:"):
            rule_min_p[d.split(":", 1)[1]] += 1
    fa102_ix = fa102_indices(fa_recs)
    fa102 = [fa_recs[k] for k in fa102_ix]

    # DET_base
    mr_b = match_events(every, labels, b_s, a_s)
    first_b = first_matches(every, labels, before, after)
    det = [lid for lid, w in first_b.items() if w is not None]
    det_recs = {}
    for lid in det:
        _, sym, ls, le, src = lab[lid]
        f0, f1, _tech = first_b[lid]
        pk = rows.peak(sym, f0, f1)
        vr = pct_rank(vols.get((sym, day_of_us(ls)), float("nan")), ref)
        rec = record(rows, sym, f0, pk, rows.at(sym, f0), (f1 - f0) / MIN_US, vr)
        lo, hi = ls - before, le + after
        rec.update(
            label_id=lid,
            source=src,
            hour=int((f0 // HOUR_US) % 24),
            window=(int(lo), int(hi)),
            base_peak_F_over_tau=ratio(rows.F[pk], tau) if pk is not None else None,
            base_min_p_detector=min_p_detector(rows, pk),
            base_layers_over_tau=int((rows.nlp[pk] >= tau).sum()) if pk is not None else None,
            fired102_at_peak=bool(fired102[pk]) if pk is not None else None,
            fired102_in_window=any_in(fired102, rows, sym, lo, hi),
            correct_base=bool(mr_b.detected_correct[lid]),
        )
        det_recs[lid] = rec
    del fired102

    out_v = {}
    for v in VARIANTS:
        t0 = time.time()
        dets_v, naming_v = views[v]
        chief_v, tau_v, rows_v, every_v, normal_v, fired_v = variant_view(
            st, rows, dets_v, naming_v, budget
        )
        mr_v = match_events(every_v, labels, b_s, a_s)
        first_v = first_matches(every_v, labels, before, after)
        lost, kept = split_lost(det, first_v)
        per_pump = []
        for lid in det:
            r = det_recs[lid]
            sym, (lo, hi) = r["symbol"], r["window"]
            j = rows_v.peak(sym, lo, hi)
            f_v = float(rows_v.F[j]) if j is not None else None
            r_v = {
                "label_id": lid,
                "lost": first_v[lid] is None,
                "v_best_F_over_tau_v": ratio(f_v, tau_v),
                "v_best_F_over_tau_base": ratio(f_v, tau),
                "v_min_p_detector": min_p_detector(rows_v, j),
                "correct_v": bool(mr_v.detected_correct[lid]),
                "rev3_fired_in_window": any_in(fired_v, rows_v, sym, lo, hi)
                if fired_v is not None
                else None,
            }
            if r_v["lost"]:
                r_v["reason"] = lost_reason(f_v, tau, tau_v)
            per_pump.append(r_v)
        gone = gone_indices(fa102_ix, fa_recs, normal_v)
        fa_on_v = unmatched_onsets(normal_v, labels, b_s, a_s)
        out_v[v] = {
            "tau": tau_v,
            "tau_saturated": bool(chief_v.tau_saturated),
            "detectors": [d.name for d in chief_v.detectors],
            "naming": [d.name for d in chief_v.naming],
            "lost": lost,
            "kept": kept,
            "per_pump": per_pump,
            "fa102_gone_ix": gone,
            "n_fa": len(fa_on_v),
            "n_det": int(sum(mr_v.detected_any.values())),
            "n_correct": int(sum(mr_v.detected_correct.values())),
            "det_correct_lost": sum(
                1 for lid in det if mr_b.detected_correct[lid] and not mr_v.detected_correct[lid]
            ),
        }
        del rows_v, every_v, normal_v, fired_v, chief_v
        gc.collect()
        print(
            f"{v}: tau {tau_v:.3f}, lost {len(lost)}/{len(det)} in {time.time() - t0:.0f} s",
            flush=True,
        )

    base = {"fa_recs": fa_recs, "fa102": fa102, "det_recs": det_recs, "rule_min_p": rule_min_p}
    return summarize(st, rows, tau, budget, seed, inputs, base, out_v)


# ------------------------------------------------------------------ summary
PUMP_KEYS = (
    "label_id",
    "symbol",
    "source",
    "onset_us",
    "hour",
    "vol_rank",
    "base_peak_F_over_tau",
    "base_min_p_detector",
    "base_layers_over_tau",
    "fired102_at_peak",
    "fired102_in_window",
    "correct_base",
)


def set_summary(rows: Rows, recs: list[dict], tau: float, n_det: int, pumps: bool) -> dict:
    """Count (and share of DET_base), the M7 profile (features at onset, hours, vol rank, layers)
    with features at the base peak row, and the symbol / source context."""
    peaks, _ = unique_rows(r["peak"] for r in recs)
    ctx = context(recs)
    if not pumps:
        ctx["source"] = None
    out = {
        "n": len(recs),
        "share_of_det_base": len(recs) / n_det if n_det else None,
        "profile": profile(rows, recs, tau),
        "features_base_peak": {c: med_iqr(rows.feat[peaks, k]) for k, c in enumerate(FEATURES)},
        "context": ctx,
    }
    if pumps:
        out["fired102_in_window"] = {
            "n": sum(1 for r in recs if r["fired102_in_window"]),
            "share": (sum(1 for r in recs if r["fired102_in_window"]) / len(recs))
            if recs
            else None,
        }
        out["base_min_p_detector"] = dict(Counter(r["base_min_p_detector"] for r in recs))
    return out


def auc_pair(rows: Rows, a: list[dict], b: list[dict]) -> dict:
    """Onset-row and base-peak-row AUC tables of set `a` vs set `b` (distinct rows only)."""
    out = {}
    for anchor in ("onset_row", "peak"):
        ra, da = unique_rows(r[anchor] for r in a)
        rb, db = unique_rows(r[anchor] for r in b)
        t = auc_table(rows, ra, rb, flag_at=AUC_FLAG)
        out[anchor] = {"table": t, "flagged": flagged(t), "dup_dropped": [da, db]}
    return out


def lost_pump_row(p: dict) -> dict:
    keys = (
        *PUMP_KEYS,
        "v_best_F_over_tau_v",
        "v_best_F_over_tau_base",
        "v_min_p_detector",
        "rev3_fired_in_window",
        "correct_v",
        "reason",
    )
    return {k: p[k] for k in keys}


def summarize(st, rows, tau, budget, seed, inputs, base, out_v) -> dict:
    """The JSON result from the base sets (`base`) and the per-variant views (`out_v`)."""
    fa_recs, fa102, det_recs = base["fa_recs"], base["fa102"], base["det_recs"]
    det = list(det_recs)
    n_det = len(det)
    sets = {
        "DET_base": set_summary(rows, list(det_recs.values()), tau, n_det, True),
        "FA102": set_summary(rows, fa102, tau, n_det, False),
    }
    variants, aucs = {}, {}
    for v, o in out_v.items():
        by_lid = {p["label_id"]: p for p in o["per_pump"]}
        lost = [{**det_recs[x], **by_lid[x]} for x in o["lost"]]
        kept = [{**det_recs[x], **by_lid[x]} for x in o["kept"]]
        gone = [fa_recs[k] for k in o["fa102_gone_ix"]]
        sets[f"LOST_{v}"] = set_summary(rows, lost, tau, n_det, True)
        sets[f"KEPT_{v}"] = set_summary(rows, kept, tau, n_det, True)
        sets[f"FA102_gone_{v}"] = set_summary(rows, gone, tau, n_det, False)
        sets[f"FA102_gone_{v}"]["share_of_fa102"] = len(gone) / len(fa102) if fa102 else None
        aucs[f"LOST_{v}_vs_FA102"] = auc_pair(rows, lost, fa102)
        aucs[f"LOST_{v}_vs_FA102_gone_{v}"] = auc_pair(rows, lost, gone)
        variants[v] = {
            "tau": o["tau"],
            "tau_over_base": o["tau"] / tau,
            "tau_saturated": o["tau_saturated"],
            "detectors": o["detectors"],
            "naming": o["naming"],
            "n_fa": o["n_fa"],
            "n_det": o["n_det"],
            "n_correct": o["n_correct"],
            "n_lost": len(lost),
            "n_kept": len(kept),
            "det_correct_lost": o["det_correct_lost"],
            "n_fa102_gone": len(gone),
            "reasons": {k: sum(1 for p in lost if p["reason"] == k) for k in REASONS},
            "lost_v_best_F_over_tau_v": med_iqr(p["v_best_F_over_tau_v"] for p in lost),
            "lost_v_best_F_over_tau_base": med_iqr(p["v_best_F_over_tau_base"] for p in lost),
            "lost_pumps": [lost_pump_row(p) for p in lost],
        }
    return {
        "config_hash": st.ctx.config_hash,
        "split_sha12": st.ctx.split.sha12(),
        "seed": seed,
        "budget": budget,
        "tau_base": tau,
        "tau_saturated": bool(st.chief.tau_saturated),
        "ai_fusion": st.ai.as_dict(),
        "detectors": [d.name for d in st.chief.detectors],
        "naming": [d.name for d in st.chief.naming],
        "features": list(FEATURES),
        "rule_100102_inputs": inputs,
        "n_train_normal_days": len(st.train.fa_days),
        "n_train_labels": st.train.labels.height,
        "n_fa": len(fa_recs),
        "n_fa102": len(fa102),
        "fa_rule_min_p": dict(sorted(base["rule_min_p"].items(), key=lambda kv: -kv[1])),
        "n_det_base": n_det,
        "n_correct_base": sum(1 for r in det_recs.values() if r["correct_base"]),
        "variants": variants,
        "sets": sets,
        "auc": aucs,
        "notes": {
            "reasons": "a: F_v < tau_base; b: tau_base <= F_v < tau_v; c: other (F_v = highest "
            "variant F in [t_start - before_s, t_end + after_s])",
            "auc": "AUC = P(a > b) + 0.5 P(a = b) on finite values; flag at >= 0.70 or <= 0.30; "
            "descriptive, small n, no significance",
            "fa102": "base FA whose peak-F row has its smallest p on the rule layer, from rule "
            f"{SID} (fa_rule_min_p counts every rule)",
            "onset": "pumps: first row of the first matched base episode; FA: episode start",
            "peak": "the highest base-F row of that episode",
        },
        "skipped": {k: dict(v) for k, v in (("train", st.train.skipped), ("cal", st.cal.skipped))},
    }


# ------------------------------------------------------------------ output
def _fmt(m: dict, nd: int = 2) -> str:
    if not m["n"]:
        return "-"
    return f"{m['median']:.{nd}f} [{m['q25']:.{nd}f}, {m['q75']:.{nd}f}]"


def _f(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}"


def print_table(res: dict) -> None:
    print(
        f"base tau {res['tau_base']:.3f} (budget {res['budget']:g}); FA {res['n_fa']}, FA102 "
        f"{res['n_fa102']} (rule with min p at FA peak: {res['fa_rule_min_p']}); DET_base "
        f"{res['n_det_base']} (correct {res['n_correct_base']}) of {res['n_train_labels']}"
    )
    print(
        "variant | tau | tau/base | DET | lost | correct | correct lost | FA | FA102 gone | a/b/c"
    )
    for v, o in res["variants"].items():
        r = o["reasons"]
        print(
            f"{v} | {o['tau']:.3f} | {o['tau_over_base']:.3f} | {o['n_det']} | {o['n_lost']} | "
            f"{o['n_correct']} | {o['det_correct_lost']} | {o['n_fa']} | {o['n_fa102_gone']} | "
            f"{r['a']}/{r['b']}/{r['c']}"
        )
    S = res["sets"]
    print("set | n | /DET_base | 102 fired in window | peak F/tau (base) | vol rank | top symbol")
    for name, s in S.items():
        p = s["profile"]
        fw = s.get("fired102_in_window")
        top = s["context"]["top_symbols"]
        print(
            f"{name} | {s['n']} | {_f(s['share_of_det_base'])} | "
            f"{_f(fw['share']) if fw else '-'} | {_fmt(p['peak_F_over_tau'])} | "
            f"{_fmt(p['vol_rank'])} | {top[0]['symbol'] + ':' + str(top[0]['n']) if top else '-'}"
        )
    print("feature at onset (median [IQR]) | " + " | ".join(S))
    for c in res["features"]:
        print(f"{c} | " + " | ".join(_fmt(S[k]["profile"]["features_onset"][c]) for k in S))
    print("set | hours 00-05/06-11/12-17/18-23 | source sapienza/hu/both")
    for name, s in S.items():
        hb = s["profile"]["hour_blocks"]
        src = s["context"]["source"]
        sc = "/".join(str(src[k]["n"]) for k in SOURCES) if src else "-"
        print(f"{name} | " + "/".join(f"{hb[k]['n']}" for k in hb) + f" | {sc}")
    for v, o in res["variants"].items():
        print(
            f"LOST {v}: label | symbol | src | hour | base F/tau | base min p | 102 fired "
            "(peak/window) | v F/tau_v | v F/tau_base | reason"
        )
        for p in o["lost_pumps"]:
            print(
                f"  {p['label_id']} | {p['symbol']} | {p['source']} | {p['hour']} | "
                f"{_f(p['base_peak_F_over_tau'])} | {p['base_min_p_detector']} | "
                f"{p['fired102_at_peak']}/{p['fired102_in_window']} | "
                f"{_f(p['v_best_F_over_tau_v'])} | {_f(p['v_best_F_over_tau_base'])} | "
                f"{p['reason']}"
            )
    print("AUC (onset row; n_a/n_b) | " + " | ".join(res["auc"]))
    for c in res["features"]:
        cells = []
        for t in res["auc"].values():
            x = t["onset_row"]["table"][c]
            cells.append(f"{_f(x['auc'], 3)}{'*' if x['flag'] else ''} ({x['n_a']}/{x['n_b']})")
        print(f"{c} | " + " | ".join(cells))
    for name, t in res["auc"].items():
        for anchor in ("onset_row", "peak"):
            fl = t[anchor]["flagged"]
            got = ", ".join(f"{x['feature']} {x['auc']:.3f} (n {x['n_a']}/{x['n_b']})" for x in fl)
            print(f"flagged {name} @ {anchor}: {got or 'none'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    cfg = load_settings(args.config) if args.config else load_settings()
    if cfg.paths.data_dir.resolve() in out_path.parents:
        print("--out must be outside data/", file=sys.stderr)
        return 1
    t_start = time.time()
    res = on_db_copy(cfg, "m9diag_", lambda store: run(cfg, store, args.budget, args.seed))
    res["wall_s"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print_table(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
