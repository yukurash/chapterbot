from pathlib import Path

from chapterbot import cli, config


def test_data_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAPTERBOT_DATA_DIR", str(tmp_path))
    assert config.data_dir() == tmp_path.resolve()
    assert config.paths().audio == tmp_path.resolve() / "audio"


def test_default_data_dir_is_outside_repo(monkeypatch):
    monkeypatch.delenv("CHAPTERBOT_DATA_DIR", raising=False)
    assert not config.is_inside_repo(config.data_dir())
    assert config.is_inside_repo(Path(config.__file__))


def test_doctor_reports_missing_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHAPTERBOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("AMIVOICE_APPKEY", raising=False)
    assert cli.main(["doctor"]) == 1
    assert "AMIVOICE_APPKEY: not set" in capsys.readouterr().out
