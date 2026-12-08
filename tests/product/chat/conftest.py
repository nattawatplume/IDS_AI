"""Shared chat fixtures: an AppState on a tmp Store with stored alerts. No network, no real DB."""

from datetime import date
from types import SimpleNamespace

import pytest

from idsai.ai.auditor import Auditor
from idsai.config import load_settings
from idsai.contracts.alert import Alert, DetectorRef
from idsai.data.store import Store
from idsai.product.api import AppState
from tests.synth import day_us

S = 1_000_000
SYM = "TESTBTC"
D_US = day_us(date(2025, 3, 2))


def make_alert(aid="a1", ts=D_US + 3600 * S, symbol=SYM, **kw) -> Alert:
    base = dict(
        alert_id=aid,
        ts_event_us=ts,
        symbol=symbol,
        technique_id="MM-T001",
        severity=2,
        status="open",
        fused_p=0.0004,
        detectors=[DetectorRef(name="rule.x", layer="rule", p=0.01, score=1.0)],
        agreement=2,
        evidence=[("z_quote_vol_60", 7.1, 7.1), ("ret_60", 0.042, 0.5)],
        window=(ts - 60 * S, ts),
        dedup_key="k",
        suppress_for_s=60,
        config_hash="h",
        model_versions={},
        provenance="replay",
    )
    base.update(kw)
    return Alert(**base)


class FakePipe:
    def __init__(self, latest_us: int):
        self.latest_us = latest_us
        self.mode = "replay"
        self.chief = SimpleNamespace(tau=3.5)

    def last_point(self, symbol):
        return {"t_end_us": self.latest_us, "F": 1.5, "close": 100.0}

    def quote_vols(self, symbol):
        return []


@pytest.fixture
def chat_state(tmp_path):
    cfg = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path / "d"), "app_db": str(tmp_path / "a.duckdb")}}
    )
    store = Store(cfg.paths.data_dir, cfg.paths.app_db)
    for i in range(7):  # 7 alerts: the overview must cap at 5
        store.upsert_alert(make_alert(f"a{i}", D_US + (3600 + i * 300) * S))
    store.upsert_alert(make_alert("o1", D_US + 3700 * S, symbol="OTHERBTC"))
    pipe = FakePipe(D_US + 7200 * S)
    state = AppState(cfg, store, "replay", pipe, None, Auditor(cfg), symbols=[SYM, "OTHERBTC"])
    yield state
    store.close()
