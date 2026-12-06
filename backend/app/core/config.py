from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(REPO_ROOT / ".env", ".env"), env_prefix="CVF_", extra="ignore")

    env: str = "development"
    database_url: str = "postgresql+psycopg://cvfactory:cvfactory@localhost:5432/cvfactory"
    storage_backend: str = "local"
    storage_root: Path = REPO_ROOT / "data"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"]
    log_level: str = "INFO"
    log_json: bool = True

    # Upload limits
    max_upload_mb: int = 4096
    max_zip_uncompressed_mb: int = 8192
    max_zip_entries: int = 50_000

    # Worker
    worker_poll_seconds: float = 1.0
    worker_heartbeat_seconds: float = 5.0
    worker_stale_after_seconds: float = 60.0
    worker_queues: list[str] = Field(default_factory=lambda: ["cpu", "api"])
    # One thread per lane; jobs in different lanes run side by side. Training (gpu) gets its own lane so a
    # multi-hour run never blocks uploads, annotation or exports - and two trainings never share the GPU.
    worker_lanes: list[list[str]] = Field(default_factory=lambda: [["cpu", "api"], ["gpu"]])

    # Training
    model_cache_dir: Path | None = None  # RF-DETR pretrained weights; default <storage_root>/models
    trainer: str = "auto"  # "fake" runs a tiny synthetic trainer (tests / dry runs)
    training_stop_grace_seconds: float = 900.0  # how long "stop after this epoch" may take before a hard stop

    # Providers. Keys come from the environment only; never stored in the DB or returned by the API.
    dashscope_api_key: str | None = Field(None, validation_alias=AliasChoices("DASHSCOPE_API_KEY", "CVF_DASHSCOPE_API_KEY"))
    dashscope_base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    vlmrun_api_key: str | None = Field(None, validation_alias=AliasChoices("VLMRUN_API_KEY", "CVF_VLMRUN_API_KEY"))
    vlmrun_gateway_url: str = "https://gateway.vlm.run/openai"
    vlmrun_allow_anonymous: bool = False  # anonymous gateway use is heavily rate limited (10/min, 100/day)
    sam_remote_url: str | None = Field(None, validation_alias=AliasChoices("SAM_REMOTE_URL", "CVF_SAM_REMOTE_URL"))
    sam_remote_token: str | None = Field(None, validation_alias=AliasChoices("SAM_REMOTE_TOKEN", "CVF_SAM_REMOTE_TOKEN"))
    provider_timeout_seconds: float = 120.0
    provider_max_retries: int = 4

    thumbnail_size: int = 320


@lru_cache
def get_settings() -> Settings:
    return Settings()
