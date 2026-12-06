import pytest

from mm.cli import main


@pytest.mark.parametrize(
    "argv,word",
    [
        (["bench", "--ticks", "50"], "ticks"),
        (["bench", "--seeds", "1"], "seeds"),
        (["bench", "--config", "missing.toml"], "not found"),
        (["simulate", "--ticks", "0"], "ticks"),
        (["simulate", "--seed", "-1"], "seed"),
        (["simulate", "--agent-config", "missing.toml"], "not found"),
    ],
)
def test_bad_arguments_exit_2_with_message(argv, word, capsys):
    assert main(argv) == 2
    assert word in capsys.readouterr().err


def test_bad_processes_and_out_dir_rejected_before_running(tmp_path, capsys):
    assert main(["bench", "--processes", "0"]) == 2
    assert "processes" in capsys.readouterr().err
    assert main(["bench", "--out", str(tmp_path)]) == 2
    assert "directory" in capsys.readouterr().err


def test_unknown_regime_rejected_by_parser():
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--regime", "crazy"])
    assert exc.value.code == 2
