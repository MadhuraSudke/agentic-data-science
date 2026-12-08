"""Validated application settings loaded from environment variables."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_ds.domain.enums import LLMProvider

# Fields where an explicitly blank value is meaningful (e.g. stateless mode).
_ALLOW_BLANK = frozenset({"database_url", "gemini_api_key", "gemini_model"})


class Settings(BaseModel):
    """Deployment-specific configuration (document 04, Part E)."""

    app_env: str = "development"
    app_name: str = "Agentic Data Science"
    database_url: str = "sqlite:///./artifacts/agentic_ds.db"
    artifact_dir: Path = Path("./artifacts")
    max_upload_mb: int = Field(25, gt=0)
    max_rows: int = Field(250_000, gt=0)
    max_columns: int = Field(500, gt=0)
    random_seed: int = 42
    default_test_size: float = Field(0.2, gt=0.0, lt=0.5)
    llm_provider: LLMProvider = LLMProvider.NONE
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:latest"
    gemini_api_key: str = ""
    gemini_model: str = ""
    sample_dataset_path: Path = Path("data/samples/sample_small.csv")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables (field name upper-cased)."""
        source = os.environ if env is None else env
        values: dict[str, str] = {}
        for name in cls.model_fields:
            raw = source.get(name.upper())
            if raw is None or (raw == "" and name not in _ALLOW_BLANK):
                continue
            values[name] = raw
        return cls.model_validate(values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object."""
    return Settings.from_env()


def get_logger(name: str) -> logging.Logger:
    """Return a logger; configure root logging once with a structured-ish format."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    return logging.getLogger(name)