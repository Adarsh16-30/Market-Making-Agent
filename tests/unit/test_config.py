from pathlib import Path

from mm.config import AgentConfig, BaselineConfig, load_agent_config, load_bench_config
from mm.market.regimes import REGIME_NAMES, regime

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_agent_toml_matches_dataclass_defaults():
    assert load_agent_config(CONFIGS / "agent.toml") == AgentConfig()


def test_bench_toml_loads():
    bench = load_bench_config(CONFIGS / "benchmark.toml")
    assert bench.regimes == REGIME_NAMES
    assert list(bench.strategies) == ["agent", "baseline", "no-inv-skew", "no-skew", "no-guard"]
    assert bench.strategies["no-inv-skew"].overrides == {"gamma": 1e-6}
    assert bench.strategies["baseline"].kind == "baseline"
    assert bench.reference == "agent"
    assert bench.compare == ("baseline", "no-inv-skew", "no-skew", "no-guard")
    assert bench.matches == (("agent", "baseline"), ("agent", "agent"))
    assert (bench.seeds, bench.seed_start, bench.ticks) == (12, 1000, 10_000)
    assert bench.jitter_fields == ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")


def test_market_validate_accepts_arrays():
    assert regime("switching").validate().sigma.shape == (4000,)


def test_baseline_defaults_validate():
    assert BaselineConfig().validate() == BaselineConfig(half=2, size=5, max_inv=50)
