from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
	model_config = SettingsConfigDict(
		env_file=".env",
		env_file_encoding="utf-8",
		env_ignore_empty=True,
		case_sensitive=False,
		extra="ignore",
	)

	name: str = "Agent Alpha"
	version: str = "0.1.0"
	type: str = "production"

	log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

	@field_validator("log_level", mode="before")
	@classmethod
	def normalize_log_level(cls, value: object) -> object:
		if isinstance(value, str):
			return value.strip().upper() or "INFO"
		return value

	google_api_key: SecretStr
	nvidia_api_key: SecretStr
	langfuse_secret_key: SecretStr
	langfuse_public_key: str
	langfuse_base_url: AnyHttpUrl

	embedding: str
	model_1: str
	model_2: str

	redis_db: str
	chroma_dir: str | None = "data/chroma"
	api_auth_token: SecretStr | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
	return Settings()
