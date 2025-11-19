from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="HH_",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/healthhive"
    )

    # LLM / embeddings
    openai_api_key: SecretStr | None = None
    embedding_model: str = Field(default="text-embedding-3-small")
    embedding_dim: int = Field(default=1536, ge=8)

    # DB tuning
    pgvector_enabled: bool = Field(default=True)
    sql_echo: bool = Field(default=False)
    pool_size: int = Field(default=5, ge=1)
    pool_timeout: int = Field(default=30, ge=1)

    # Namespacing
    rag_schema: str = Field(default="public")


settings = Settings()
