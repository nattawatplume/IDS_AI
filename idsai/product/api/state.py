"""State shared by the API routes, and the one health report REST and WebSocket both serve.

Everything here runs on the event loop that owns the store, the bus, the replayer and the
pipeline: none of them is thread-safe.
"""

import math
from dataclasses import dataclass, field
from typing import Any

from idsai.ai.auditor import NO_DATA_TH, Auditor, Check, HealthReport
from idsai.ai.chief import FUSION_LAYERS
from idsai.bus import Bus
from idsai.config import Settings
from idsai.data.replay import Replayer
from idsai.data.store import Store
from idsai.pipeline.stream import MODES, StreamPipeline
from idsai.product.auth import LoginLimiter, SignupLimiter


@dataclass
class AppState:
    """What the routes read. `pipeline` and `replayer` may be None (no stream, no time machine).

    `symbols` is the set the API knows (default: the replayer's, else the live symbols); `injected`
    keeps the Red-Team scenarios of this app in memory, never in the store. `mode` must be the
    pipeline's: the Red-Team refusal rests on it. `budget_per_symbol_day` is the alert budget the
    loaded Chief was fitted to (the dashboard's budget meter); None falls back to the config's.
    `auth_enabled` turns on sign-in (off: every request is the built-in admin `local`); `limiter`
    holds the in-memory login lock of this app. `allow_signup` opens self sign-up (viewer role,
    rate limited by `signup_limiter`); `env_usernames` are the names seeded from IDSAI_USERS.
    `telegram` is the Telegram service (idsai.product.notify) or None when the feature is off;
    `news` the headline service (idsai.product.news) or None when CRYPTOPANIC_TOKEN is not set.
    `chat` the IDS assistant (idsai.product.chat.service.ChatService); it is always built by the
    CLI (no key means template mode), and None only in apps made without it.
    """

    cfg: Settings
    store: Store
    mode: str
    pipeline: StreamPipeline | None
    replayer: Replayer | None
    auditor: Auditor | None = None
    symbols: list[str] | None = None
    injected: list[dict[str, Any]] = field(default_factory=list)
    budget_per_symbol_day: float | None = None
    auth_enabled: bool = False
    limiter: LoginLimiter = field(default_factory=LoginLimiter)
    allow_signup: bool = False
    signup_limiter: SignupLimiter = field(default_factory=SignupLimiter)
    env_usernames: frozenset[str] = frozenset()
    telegram: Any = None  # a TelegramService when TELEGRAM_BOT_TOKEN is set, else None (off)
    news: Any = None  # a NewsService when CRYPTOPANIC_TOKEN is set, else None (off)
    chat: Any = None  # a ChatService; built in cli (None: routes make a template-only one)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.pipeline is not None and self.pipeline.mode != self.mode:
            raise ValueError(
                f"mode {self.mode!r} differs from the pipeline's {self.pipeline.mode!r}"
            )
        if self.auditor is None:
            self.auditor = Auditor(self.cfg)
        if self.symbols is None:
            live = self.cfg.live.symbols
            self.symbols = list(live) if self.replayer is None else self.replayer.symbols

    @property
    def bus(self) -> Bus | None:
        return None if self.pipeline is None else self.pipeline.bus


def clean(x: Any) -> Any:
    """`x` as strict JSON: non-finite floats become None, containers are walked, numpy scalars
    unwrapped, anything else that is not a JSON type becomes its string."""
    if x is None or isinstance(x, bool | int | str):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set | frozenset):
        return [clean(v) for v in x]
    item = getattr(x, "item", None)
    if callable(item):  # numpy scalar
        return clean(item())
    return str(x)


def _no_data(name: str, what: str) -> Check:
    return Check(name=name, status="warn", value=None, detail_th=f"{NO_DATA_TH}: {what}")


def _agreement(state: AppState) -> tuple[float, int]:
    """`(agreement_p_ai, agreement_layers)` of the running Chief, else from the config."""
    chief = getattr(state.pipeline, "chief", None)
    p, layers = getattr(chief, "ai_agreement_p", None), getattr(chief, "agreement_layers", None)
    if p is not None and layers is not None:
        return float(p), int(layers)
    c = state.cfg.chief
    if c.ai_mode == "exclude":
        return 0.0, len(FUSION_LAYERS) - 1
    return c.agreement_p * 10.0 ** (-c.ai_shift), len(FUSION_LAYERS)  # ai_shift 0 unless shift


def health(state: AppState) -> dict[str, Any]:
    """Auditor checks over what the app really has; a check without data is `warn`, never `ok`.

    For the dashboard's top bar it also carries `event_us` (the replayer's cursor; None without
    one, where the bars carry the clock), the replay bar's `replay_speed` and `replay_paused` (None
    without a replayer) and `budget_per_symbol_day`; for the alert detail the
    `agreement` thresholds: `agreement_p` (rule and stat layers), `agreement_p_ai` (the `ai`
    layer: lower under `chief.ai_mode: shift`, 0.0 under `exclude`) and `agreement_layers` (how
    many layers can agree), from the running Chief, else from the config.
    """
    pipe = state.pipeline
    rp = state.replayer
    inputs: dict[str, dict[str, Any]] = {}
    missing: list[Check] = []
    samples = list(pipe.latency_ms) if pipe is not None else []
    if samples:
        inputs["latency"] = {"samples_ms": samples}
    else:
        missing.append(_no_data("latency", "ยังไม่มีตัวอย่างเวลาแฝง (latency)"))
    if pipe is not None and state.symbols:
        # the slowest symbol decides whether the baselines are ready
        inputs["warmup"] = {"valid_samples": min(pipe.baseline_samples(s) for s in state.symbols)}
    else:
        missing.append(_no_data("warmup", "ยังไม่มี baseline"))
    report = state.auditor.report(**inputs)
    agree_ai, agree_layers = _agreement(state)
    full = HealthReport(checks=[*report.checks, *missing], ts_us=report.ts_us)
    return clean(
        {
            "overall": full.overall,
            "ts_us": full.ts_us,
            "mode": state.mode,
            "checks": [c.model_dump() for c in full.checks],
            "late_trades": None if pipe is None else pipe.late_trades(),
            "dropped": {} if state.bus is None else dict(state.bus.dropped),
            "event_us": None if rp is None else rp.cursor_us,
            "replay_speed": None if rp is None else rp.speed,
            "replay_paused": None if rp is None else rp.paused,
            "agreement_p": state.cfg.chief.agreement_p,
            "agreement_p_ai": agree_ai,
            "agreement_layers": agree_layers,
            "budget_per_symbol_day": (
                state.cfg.chief.budget_per_symbol_day
                if state.budget_per_symbol_day is None
                else state.budget_per_symbol_day
            ),
        }
    )
