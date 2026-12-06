import json
from pathlib import Path

from mm.cli import main

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "benchmark.toml"


def test_bench_writes_json_and_prints_tables(tmp_path, capsys):
    out = tmp_path / "new" / "dir" / "r.json"
    argv = ["bench", "--config", str(CONFIG), "--seeds", "2", "--ticks", "200", "--processes", "2", "--out", str(out)]
    assert main(argv) == 0

    data = json.loads(out.read_text())
    keys = ("config", "environment", "regimes", "comparisons", "head_to_head", "latency_us", "throughput_ticks_per_s")
    for key in keys:
        assert key in data
    assert set(data["regimes"]) == {"calm", "trending", "toxic", "jumpy", "switching"}
    assert set(data["comparisons"]) == {"baseline", "no-inv-skew", "no-skew", "no-guard"}
    assert set(data["head_to_head"]) == {"agent vs baseline", "agent vs agent"}
    assert data["config"]["seeds"] == 2 and data["config"]["ticks"] == 200

    text = capsys.readouterr().out
    assert "2 out-of-sample seeds x 200 ticks per run" in text
    assert "head to head: both quote into the same order flow" in text
    assert "agent quote() latency" in text


def test_simulate_prints_summary(capsys):
    assert main(["simulate", "--regime", "toxic", "--ticks", "500", "--rival", "baseline"]) == 0
    text = capsys.readouterr().out
    assert "pnl" in text and "rival" in text
