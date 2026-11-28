"""scripts/diagnose_stealth.py pure helpers (lost/kept split, lost reason, AUC with n) on stubs."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

_scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_scripts))  # diagnose_stealth imports diagnose_fa / diagnose_market by name
_spec = importlib.util.spec_from_file_location("diagnose_stealth", _scripts / "diagnose_stealth.py")
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)
fa = sys.modules["diagnose_fa"]


def test_split_lost():
    det = ["a", "b", "c", "d"]
    matched = {"a": (1, 2, "MM-T001"), "b": None, "c": (5, 6, "MM-T000")}  # "d" absent = lost
    assert ds.split_lost(det, matched) == (["b", "d"], ["a", "c"])
    assert ds.split_lost([], matched) == ([], [])


def test_lost_reason():
    tau_b, tau_v = 3.0, 3.5
    assert ds.lost_reason(2.0, tau_b, tau_v) == "a"  # below even the base tau
    assert ds.lost_reason(3.0, tau_b, tau_v) == "b"  # clears the base tau, not the refit one
    assert ds.lost_reason(3.4, tau_b, tau_v) == "b"
    assert ds.lost_reason(3.5, tau_b, tau_v) == "c"  # over tau_v yet unmatched
    assert ds.lost_reason(None, tau_b, tau_v) == "c"
    assert ds.lost_reason(float("nan"), tau_b, tau_v) == "c"
    # tau fell: under tau_v is under tau_base too -> (a); never (b)
    assert ds.lost_reason(2.5, 3.0, 2.8) == "a"
    assert ds.lost_reason(2.9, 3.0, 2.8) == "c"


def test_fa102_indices():
    recs = [
        {"min_p_detector": "rules:100102"},
        {"min_p_detector": "rules:100601"},
        {"min_p_detector": "robust_z"},
        {"min_p_detector": None},
        {"min_p_detector": "rules:100102"},
        {},
    ]
    assert ds.fa102_indices(recs) == [0, 4]
    assert ds.fa102_indices(recs, "100601") == [1]
    assert ds.fa102_indices([]) == []


def test_gone_indices():
    recs = [
        {"symbol": "AAA", "window": (10, 20)},
        {"symbol": "AAA", "window": (30, 40)},
        {"symbol": "BBB", "window": (10, 20)},
        {"symbol": "CCC", "window": (5, 6)},
    ]
    al = [
        SimpleNamespace(symbol="AAA", window=(20, 25)),  # touches rec 0 at its end (inclusive)
        SimpleNamespace(symbol="BBB", window=(21, 29)),  # after rec 2: no overlap
        SimpleNamespace(symbol="CCC", window=(0, 100)),  # covers rec 3
    ]
    assert ds.gone_indices([0, 1, 2, 3], recs, al) == [1, 2]
    assert ds.gone_indices([1, 3], recs, al) == [1]  # only the given indices
    assert ds.gone_indices([0, 2], recs, []) == [0, 2]  # no variant episode: all gone


def test_auc_n_counts_and_flag():
    x = fa.auc_n([3, 4, 5, np.nan], [0, 1, 2], flag_at=ds.AUC_FLAG)
    assert x == {"auc": 1.0, "n_a": 3, "n_b": 3, "flag": True}
    x = fa.auc_n([1, 2], [1, 2], flag_at=ds.AUC_FLAG)
    assert (x["auc"], x["flag"]) == (0.5, False)
    # 0.70 flags at 0.20 (M9) and at 0.15 (M7 default); 0.67 only at 0.15
    a, b = [1, 2, 3], [0, 1.5, 2.5]  # pairs: 1>0, 2>0, 2>1.5, 3>0, 3>1.5, 3>2.5 -> 6/9
    assert fa.auc_n(a, b)["auc"] == pytest.approx(2 / 3)
    assert fa.auc_n(a, b)["flag"] and not fa.auc_n(a, b, flag_at=ds.AUC_FLAG)["flag"]
    e = fa.auc_n([], [1.0], flag_at=ds.AUC_FLAG)
    assert math.isnan(e["auc"]) and (e["n_a"], e["n_b"], e["flag"]) == (0, 1, False)


def test_rule_inputs_cover_rev1_and_rev3():
    got = ds.rule_inputs()
    assert got == ["cusum_imb", "ret_1800", "buy_imb_1800", "z_n_trades_60"]
    assert set(got) <= set(fa.FEATURES)


# ------------------------------------------------------------------ Rows-based helpers on stubs
class _Det:
    def __init__(self, name, layer, sid=None):
        self.name, self.layer, self.signature_id = name, layer, sid


_BASE = [
    _Det("rule.100102", "rule", 100102),
    _Det("stat.robust_z", "stat"),
    _Det("stat.cusum", "stat"),
    _Det("ai.iforest", "ai"),
]
_ACT = [_Det("rule.100102.rev3", "rule", 100102), *_BASE[1:]]


def _frame(p_rows, dets, with_feats=True):
    p = np.asarray(p_rows, dtype=np.float64)
    nlp = -np.log10(p)
    nlp[:, 3] = np.maximum(0.0, nlp[:, 3] - 1.0)
    n = p.shape[0]
    cols = {"symbol": ["AAA"] * n, "t_end_us": [(i + 1) * 10 * fa.S_US for i in range(n)]}
    for j, d in enumerate(dets):
        cols[f"p__{d.name}"] = p[:, j]
    cols["F"] = nlp.max(axis=1)
    if with_feats:
        for c in fa.KEEP:
            cols[c] = np.arange(n, dtype=np.float64)
    # stored out of order: Rows and the rev 3 lookup must both sort by (symbol, t_end_us)
    return pl.DataFrame(cols).reverse()


def _rows(p_rows, dets=_BASE, with_feats=True):
    st = SimpleNamespace(
        fused=_frame(p_rows, dets, with_feats),
        chief=SimpleNamespace(fused_detectors=dets),
        ai=SimpleNamespace(mode="shift", shift=1.0),
    )
    return fa.Rows(st, with_features=with_feats)


def test_min_p_detector_and_any_in():
    one = 1.0
    rows = _rows([[1e-4, one, one, one], [one, 1e-3, one, one], [one] * 4])
    assert ds.min_p_detector(rows, 0) == "rules:100102"
    assert ds.min_p_detector(rows, 1) == "robust_z"
    assert ds.min_p_detector(rows, 2) is None  # every p = 1
    assert ds.min_p_detector(rows, None) is None
    flags = np.array([False, True, False])
    t = rows.t
    assert ds.any_in(flags, rows, "AAA", int(t[0]), int(t[2]))
    assert not ds.any_in(flags, rows, "AAA", int(t[2]), int(t[2]) + 5)
    assert not ds.any_in(flags, rows, "ZZZ", 0, int(t[2]))


def test_context_symbols_and_sources():
    recs = [
        {"symbol": "B", "source": "hu"},
        {"symbol": "A", "source": "sapienza"},
        {"symbol": "B", "source": "hu+sapienza"},
    ]
    c = ds.context(recs)
    assert c["n_symbols"] == 2 and c["top_symbols"][0] == {"symbol": "B", "n": 2}
    assert c["top_symbol_share"] == pytest.approx(2 / 3)
    assert c["source"]["hu"]["n"] == 1 and c["source"]["hu+sapienza"]["n"] == 1
    assert ds.context([])["top_symbol_share"] is None


def test_variant_view_aligns_rows_and_reads_rev3(monkeypatch):
    one = 1.0
    p_base = [[1e-4, one, one, one], [one, 1e-3, one, one], [one] * 4]
    base = _rows(p_base)
    # act: rev 3 fires only on the third row (sorted order)
    fused_v = _frame([[one, one, one, one], [one, 1e-3, one, one], [1e-5, one, one, one]], _ACT)
    chief_v = SimpleNamespace(fused_detectors=_ACT, tau_saturated=False)
    monkeypatch.setattr(ds, "refit", lambda st, dets, naming, budget: (chief_v, 3.2, fused_v))
    monkeypatch.setattr(ds, "episodes_of", lambda chief, fused, tau, days: (["e"], ["n"]))
    st = SimpleNamespace(
        ai=SimpleNamespace(mode="shift", shift=1.0), train=SimpleNamespace(fa_days=[])
    )
    chief, tau, rows_v, every, normal, fired = ds.variant_view(st, base, _ACT, [], 2.0)
    assert (chief, tau, every, normal) == (chief_v, 3.2, ["e"], ["n"])
    assert rows_v.feat is None and list(rows_v.rule) == [None, None, "100102"]
    assert list(fired) == [False, False, True]
    # attr: rule 100102 is out of F (another rule stays), so there is no rev 3 array
    attr = [_Det("rule.100104", "rule", 100104), *_BASE[1:]]
    fused_a = _frame([[one, one, one, one], [one, 1e-3, one, one], [one] * 4], attr)
    chief_a = SimpleNamespace(fused_detectors=attr, tau_saturated=False)
    monkeypatch.setattr(ds, "refit", lambda st, dets, naming, budget: (chief_a, 3.0, fused_a))
    *_, fired = ds.variant_view(st, base, attr, [], 2.0)
    assert fired is None
