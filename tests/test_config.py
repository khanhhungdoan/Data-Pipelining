import pytest

from pipeline import config


def test_database_url_missing_gives_clear_error(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        config.database_url()


def test_database_url_is_read_from_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", " postgresql://u:p@h/db ")
    assert config.database_url() == "postgresql://u:p@h/db"
