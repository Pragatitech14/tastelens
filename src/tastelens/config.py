"""Application settings, read from environment variables or a local `.env` file."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["none", "low", "medium", "high"]


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden with a `TASTELENS_` variable."""

    model_config = SettingsConfigDict(
        env_prefix="TASTELENS_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    llm_model: str = "gpt-6-luna"
    reasoning_effort: ReasoningEffort = "low"
    max_output_tokens: int = Field(default=4_000, gt=0)
    budget_usd: Decimal = Field(default=Decimal("10"), ge=0)
    llm_concurrency: int = Field(default=8, ge=1, le=64)

    data_dir: Path = Path("data")
    state_dir: Path = Path("state")
    reports_dir: Path = Path("reports")
    web_dir: Path = Path("web/dist")

    candidate_pool: int = Field(default=50, ge=10, le=200)
    requests_per_minute: int = Field(default=20, ge=1)

    @property
    def raw_dir(self) -> Path:
        """Directory for downloaded dataset archives."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Directory for cleaned, split data."""
        return self.data_dir / "processed"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
