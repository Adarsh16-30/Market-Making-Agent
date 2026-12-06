import dataclasses
import math
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np

from mm.errors import ConfigError

PER_TICK = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed", "arb")
KINDS = ("market_maker", "baseline")


def _check(ok: Any, message: str) -> None:
    if not ok:
        raise ConfigError(message)


def _whole(x: Any) -> bool:
    return isinstance(x, int | np.integer) and not isinstance(x, bool)


def _num(x: Any) -> bool:
    """A finite real number; TOML booleans and quoted numbers don't count."""
    return isinstance(x, int | float | np.integer | np.floating) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class MarketConfig:
    start: float = 10_000  # fair value in ticks
    sigma: float | np.ndarray = 0.5  # per-tick volatility, ticks
    drift: float | np.ndarray = 0.0  # trend per tick, sign flips at random
    jump_rate: float | np.ndarray = 0.0
    jump_size: float | np.ndarray = 0.0
    noise: float | np.ndarray = 1.0  # Poisson arrival rates per tick
    informed: float | np.ndarray = 0.1
    arb: float | np.ndarray = 1.0
    buy_prob: float = 0.5  # noise trader side bias
    horizon: int = 10  # how far ahead informed traders see
    bg_half: float = 2.0  # half-width of the rest of the market's quote
    max_lot: int = 5

    def validate(self) -> "MarketConfig":
        _check(math.isfinite(self.start) and self.start > 0, "start must be a positive price")
        for name in PER_TICK:
            _check(np.all(np.asarray(getattr(self, name), dtype=float) >= 0), f"{name} must be >= 0")
        _check(_num(self.buy_prob) and 0 <= self.buy_prob <= 1, "buy_prob must be within [0, 1]")
        _check(_whole(self.horizon) and self.horizon >= 1, "horizon must be a whole number of ticks >= 1")
        _check(
            _num(self.bg_half) and self.bg_half > 0,
            "bg_half must be > 0, otherwise the background quote can sit on fair value",
        )
        _check(_whole(self.max_lot) and self.max_lot >= 1, "max_lot must be a whole number >= 1")
        return self


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.01  # risk aversion
    kappa: float = 0.5  # spread calibration in the A-S half-spread
    tau: float = 20  # rolling risk horizon, ticks
    size: int = 5
    max_inv: int = 50
    max_drawdown: float = 5_000
    alpha: float = 0.02  # EWMA weight
    flow_skew: float = 1.0
    jump_k: float = 4.0
    cooldown: int = 5

    def validate(self) -> "AgentConfig":
        for name in ("gamma", "kappa", "tau"):
            _check(_num(getattr(self, name)) and getattr(self, name) > 0, f"{name} must be a finite number > 0")
        _check(_whole(self.size) and self.size >= 1, "size must be a whole number >= 1")
        _check(_whole(self.max_inv) and self.max_inv >= 1, "max_inv must be a whole number >= 1")
        # inf is allowed and means "no kill switch"
        md = self.max_drawdown
        _check((_num(md) or md == math.inf) and md > 0, "max_drawdown must be > 0")
        _check(_num(self.alpha) and 0 < self.alpha <= 1, "alpha must be within (0, 1]")
        _check(_num(self.flow_skew), "flow_skew must be a finite number")
        _check(_num(self.jump_k) and self.jump_k > 0, "jump_k must be a finite number > 0")
        _check(_whole(self.cooldown) and self.cooldown >= 0, "cooldown must be a whole number >= 0")
        return self


@dataclass(frozen=True)
class BaselineConfig:
    half: float = 2
    size: int = 5
    max_inv: int = 50

    def validate(self) -> "BaselineConfig":
        _check(_num(self.half) and self.half > 0, "half must be a finite number > 0")
        _check(_whole(self.size) and self.size >= 1, "size must be a whole number >= 1")
        _check(_whole(self.max_inv) and self.max_inv >= 1, "max_inv must be a whole number >= 1")
        return self


@dataclass(frozen=True)
class StrategySpec:
    kind: Literal["market_maker", "baseline"]
    overrides: dict[str, Any] = field(default_factory=dict)

    def defaults(self) -> AgentConfig | BaselineConfig:
        return AgentConfig() if self.kind == "market_maker" else BaselineConfig()


@dataclass(frozen=True)
class BenchConfig:
    seeds: int = 12
    seed_start: int = 1000
    ticks: int = 10_000
    regimes: tuple[str, ...] = ("calm", "trending", "toxic", "jumpy", "switching")
    jitter_fields: tuple[str, ...] = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")
    jitter_low: float = 0.7
    jitter_high: float = 1.3
    strategies: dict[str, StrategySpec] = field(default_factory=dict)
    reference: str = "agent"
    compare: tuple[str, ...] = ()
    matches: tuple[tuple[str, str], ...] = ()

    def validate(self) -> "BenchConfig":
        from mm.market.regimes import REGIMES

        _check(_whole(self.seeds) and self.seeds >= 2, "seeds must be >= 2 to compare strategies")
        _check(_whole(self.ticks) and self.ticks >= 100, "ticks must be >= 100 (Sharpe uses 100-tick blocks)")
        _check(_whole(self.seed_start) and self.seed_start >= 0, "seed_start must be >= 0")
        _check(self.regimes, "regimes must list at least one regime")
        for name in self.regimes:
            _check(name in REGIMES, f"unknown regime '{name}'")
        for name in self.jitter_fields:
            _check(name in PER_TICK, f"'{name}' cannot be jittered")
        _check(
            _num(self.jitter_low) and _num(self.jitter_high) and 0 < self.jitter_low <= self.jitter_high,
            "jitter range must be finite numbers with 0 < low <= high",
        )
        for name, spec in self.strategies.items():
            _check(spec.kind in KINDS, f"strategy '{name}' has unknown kind '{spec.kind}'")
            known = {f.name for f in dataclasses.fields(spec.defaults())}
            for key in spec.overrides:
                _check(key in known, f"strategy '{name}' has unknown override '{key}'")
            dataclasses.replace(spec.defaults(), **spec.overrides).validate()
        used = [self.reference, *self.compare, *(name for match in self.matches for name in match)]
        for name in used:
            _check(name in self.strategies, f"strategy '{name}' is used but not defined")
        return self


def _read(path: str | Path) -> dict[str, Any]:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _only(table: dict[str, Any], allowed: set[str], section: str) -> None:
    for key in table:
        _check(key in allowed, f"unknown key '{key}' in [{section}]")


T = TypeVar("T", AgentConfig, BaselineConfig)


def _build(cls: type[T], values: dict[str, Any], section: str) -> T:
    _only(values, {f.name for f in dataclasses.fields(cls)}, section)
    return cls(**values).validate()


@contextmanager
def _malformed(path: str | Path) -> Iterator[None]:
    """A table where a value was expected, a missing key, and so on: report it as a config problem."""
    try:
        yield
    except ConfigError:
        raise
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise ConfigError(f"{path}: malformed config ({type(e).__name__}: {e})") from None


def load_agent_config(path: str | Path) -> AgentConfig:
    data = _read(path)
    with _malformed(path):
        _only(data, {"agent"}, "top level")
        return _build(AgentConfig, data.get("agent", {}), "agent")


def load_bench_config(path: str | Path) -> BenchConfig:
    data = _read(path)
    with _malformed(path):
        return _bench_from(data)


def _bench_from(data: dict[str, Any]) -> BenchConfig:
    _only(data, {"run", "jitter", "strategies", "compare", "matches"}, "top level")
    run, jitter, compare = data.get("run", {}), data.get("jitter", {}), data.get("compare", {})
    _only(run, {"seeds", "seed_start", "ticks", "regimes"}, "run")
    _only(jitter, {"fields", "low", "high"}, "jitter")
    _only(compare, {"reference", "against"}, "compare")

    strategies = {}
    for name, table in data.get("strategies", {}).items():
        _only(table, {"kind", "overrides"}, f"strategies.{name}")
        strategies[name] = StrategySpec(table.get("kind", ""), dict(table.get("overrides", {})))
    matches = []
    for table in data.get("matches", []):
        _only(table, {"agent", "rival"}, "matches")
        _check({"agent", "rival"} <= set(table), "each [[matches]] entry needs both agent and rival")
        matches.append((table["agent"], table["rival"]))

    default = BenchConfig()
    return BenchConfig(
        seeds=run.get("seeds", default.seeds),
        seed_start=run.get("seed_start", default.seed_start),
        ticks=run.get("ticks", default.ticks),
        regimes=tuple(run.get("regimes", default.regimes)),
        jitter_fields=tuple(jitter.get("fields", default.jitter_fields)),
        jitter_low=jitter.get("low", default.jitter_low),
        jitter_high=jitter.get("high", default.jitter_high),
        strategies=strategies,
        reference=compare.get("reference", default.reference),
        compare=tuple(compare.get("against", ())),
        matches=tuple(matches),
    ).validate()
