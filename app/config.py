"""
Single place where configuration is read. Nothing else in app/ touches os.environ or
load_dotenv -- call get_settings() instead.
"""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _str(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


def _resolve_path(value: Optional[str]) -> Optional[str]:
    if value is None or value == ":memory:":
        return value
    path = Path(value)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


@dataclass(frozen=True)
class Settings:
    database_url: Optional[str] = None
    readonly_database_url: Optional[str] = None
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_path: Optional[str] = None
    qdrant_collection: str = "nl_sql_cache"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    cors_origins: tuple = ()
    max_result_rows: int = 1000
    statement_timeout_s: int = 10
    cache_threshold: float = 0.92
    fastembed_cache_path: str = str(PROJECT_ROOT / ".cache" / "fastembed")

    @classmethod
    def from_env(cls) -> "Settings":
        cors = _str("CORS_ORIGINS")
        return cls(
            database_url=_str("DATABASE_URL"),
            readonly_database_url=_str("READONLY_DATABASE_URL"),
            qdrant_url=_str("QDRANT_URL"),
            qdrant_api_key=_str("QDRANT_API_KEY"),
            qdrant_path=_resolve_path(_str("QDRANT_PATH")),
            qdrant_collection=_str("QDRANT_COLLECTION") or cls.qdrant_collection,
            openai_api_key=_str("OPENAI_API_KEY"),
            openai_model=_str("OPENAI_MODEL") or cls.openai_model,
            cors_origins=tuple(o.strip() for o in cors.split(",") if o.strip()) if cors else (),
            max_result_rows=int(_str("MAX_RESULT_ROWS") or cls.max_result_rows),
            statement_timeout_s=int(_str("STATEMENT_TIMEOUT_S") or cls.statement_timeout_s),
            cache_threshold=float(_str("CACHE_THRESHOLD") or cls.cache_threshold),
            fastembed_cache_path=_resolve_path(_str("FASTEMBED_CACHE_PATH")) or cls.fastembed_cache_path,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # explicit path: find_dotenv() walks stack frames and crashes when code arrives via stdin
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings.from_env()
