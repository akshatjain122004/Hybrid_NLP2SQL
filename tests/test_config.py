import pytest

from app.config import Settings

ENV_VARS = [
    "DATABASE_URL", "READONLY_DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "QDRANT_PATH",
    "QDRANT_COLLECTION", "OPENAI_API_KEY", "OPENAI_MODEL", "CORS_ORIGINS", "MAX_RESULT_ROWS",
    "STATEMENT_TIMEOUT_S", "CACHE_THRESHOLD",
]


@pytest.fixture
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_defaults(clean_env):
    s = Settings.from_env()
    assert s.qdrant_collection == "nl_sql_cache"
    assert s.max_result_rows == 1000
    assert s.statement_timeout_s == 10
    assert s.cache_threshold == 0.92
    assert s.openai_model == "gpt-4o-mini"
    assert s.cors_origins == ()
    assert s.database_url is None and s.qdrant_path is None


def test_cors_parsing(clean_env):
    clean_env.setenv("CORS_ORIGINS", " https://a.com, https://b.com ")
    assert Settings.from_env().cors_origins == ("https://a.com", "https://b.com")


def test_int_parsing(clean_env):
    clean_env.setenv("MAX_RESULT_ROWS", "50")
    assert Settings.from_env().max_result_rows == 50


def test_relative_qdrant_path_resolves_against_project_root(clean_env):
    from app.config import PROJECT_ROOT
    clean_env.setenv("QDRANT_PATH", ".qdrant_data")
    assert Settings.from_env().qdrant_path == str(PROJECT_ROOT / ".qdrant_data")
