import dataclasses

import pytest

from mm.config import AgentConfig, BaselineConfig, BenchConfig, StrategySpec, load_agent_config, load_bench_config
from mm.errors import ConfigError
from mm.market.regimes import regime

BENCH = BenchConfig(
    strategies={"agent": StrategySpec("market_maker", {}), "baseline": StrategySpec("baseline", {})},
    compare=("baseline",),
    matches=(("agent", "baseline"),),
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"bg_half": 0.0},
        {"sigma": -1.0},
        {"horizon": 0},
        {"buy_prob": 1.5},
        {"max_lot": 0},
        {"start": 0},
        {"noise": -0.1},
    ],
)
def test_bad_market_rejected(overrides):
    with pytest.raises(ConfigError):
        regime("calm", **overrides).validate()


@pytest.mark.parametrize(
    "overrides",
    [{"size": 0}, {"max_inv": 0}, {"max_drawdown": -1}, {"alpha": 0.0}, {"gamma": 0.0}, {"cooldown": -1}],
)
def test_bad_agent_rejected(overrides):
    with pytest.raises(ConfigError):
        dataclasses.replace(AgentConfig(), **overrides).validate()


def test_bad_baseline_rejected():
    with pytest.raises(ConfigError):
        BaselineConfig(half=0).validate()


@pytest.mark.parametrize(
    "overrides",
    [
        {"seeds": 1},
        {"ticks": 50},
        {"regimes": ("crazy",)},
        {"regimes": ()},
        {"compare": ("ghost",)},
        {"matches": (("agent", "ghost"),)},
        {"reference": "ghost"},
        {"strategies": {"agent": StrategySpec("teleporter", {})}},
    ],
)
def test_bad_bench_rejected(overrides):
    with pytest.raises(ConfigError):
        dataclasses.replace(BENCH, **overrides).validate()


def test_unknown_agent_key_named_in_error(tmp_path):
    path = tmp_path / "agent.toml"
    path.write_text("[agent]\ngama = 0.01\n")
    with pytest.raises(ConfigError, match="gama"):
        load_agent_config(path)


def test_unknown_strategy_override_rejected(tmp_path):
    path = tmp_path / "bench.toml"
    path.write_text(
        '[run]\nseeds = 2\nticks = 200\nregimes = ["calm"]\n'
        '[strategies.agent]\nkind = "market_maker"\noverrides = { gamma = 0.1, colour = 1 }\n'
        '[compare]\nreference = "agent"\nagainst = []\n'
    )
    with pytest.raises(ConfigError, match="colour"):
        load_bench_config(path)


@pytest.mark.parametrize(
    "line",
    ['gamma = "0.01"', "tau = inf", "gamma = inf", "alpha = true", "kappa = nan", 'size = "5"'],
)
def test_wrong_type_or_non_finite_agent_value_rejected(tmp_path, line):
    path = tmp_path / "agent.toml"
    path.write_text(f"[agent]\n{line}\n")
    with pytest.raises(ConfigError):
        load_agent_config(path)


BENCH_HEAD = '[run]\nseeds = 2\nticks = 200\nregimes = ["calm"]\n[compare]\nreference = "agent"\nagainst = []\n'


@pytest.mark.parametrize(
    "body",
    [
        '[jitter]\nhigh = "1.3"\n[strategies.agent]\nkind = "market_maker"\n',
        '[jitter]\nhigh = inf\n[strategies.agent]\nkind = "market_maker"\n',
        '[strategies.agent]\nkind = "market_maker"\n[[matches]]\nagent = "agent"\n',
        '[strategies.agent]\nkind = "market_maker"\noverrides = 3\n',
        '[strategies.agent]\nkind = "market_maker"\n[strategies.base]\nkind = "baseline"\noverrides = { half = inf }\n',
        "strategies = 3\n",
    ],
)
def test_malformed_bench_file_rejected(tmp_path, body):
    path = tmp_path / "bench.toml"
    path.write_text(BENCH_HEAD + body)
    with pytest.raises(ConfigError):
        load_bench_config(path)


def test_missing_file_is_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load_bench_config(tmp_path / "missing.toml")


def test_malformed_toml_is_config_error(tmp_path):
    path = tmp_path / "broken.toml"
    path.write_text("[run\nseeds = ")
    with pytest.raises(ConfigError):
        load_bench_config(path)
