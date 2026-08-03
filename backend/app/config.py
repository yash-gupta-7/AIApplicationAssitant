"""Application configuration.

Settings are read from environment variables (and an optional .env file for
local development). Defaults are safe for local development without Docker;
docker-compose.yml overrides DATABASE_URL to point at the Postgres service.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application settings.

    Attributes:
        DATABASE_URL: SQLAlchemy connection string. Defaults to a local
            SQLite file for zero-config local dev; overridden to Postgres
            via docker-compose.yml for containerized runs.
        STORAGE_BACKEND: Where generated artifacts (PDFs, uploads) are
            stored, e.g. "local" or "s3".
        S3_BUCKET: Name of the S3 bucket used when STORAGE_BACKEND is "s3".
        LLM_PROVIDER: Which LLM provider to use for tailoring: "openai",
            "anthropic", "groq", or "openrouter". Defaults to "openai" to
            match docker-compose.yml's default. Embeddings (used by section
            ranking) work under "openai" and "openrouter"; under
            "anthropic" or "groq" (no embeddings API at all), ranking is
            skipped gracefully rather than failing the tailoring run (see
            ``app.pipeline.routes.get_embedding_client_dependency``).
        LLM_API_KEY: API key for the configured LLM provider.
        JWT_SECRET: Secret used to sign/verify auth JWTs.
        CORS_ORIGINS: Comma-separated list of origins allowed to make
            cross-origin requests to the API (e.g. the frontend's dev
            server). Defaults to the frontend's docker-compose port.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "sqlite:///./dev.db"
    STORAGE_BACKEND: str = "local"
    S3_BUCKET: str = ""
    LLM_PROVIDER: str = "openai"
    LLM_API_KEY: str = ""
    JWT_SECRET: str = "dev-secret-change-me"
    CORS_ORIGINS: str = "http://localhost:3000"

    @property
    def cors_origins_list(self) -> list[str]:
        """CORS_ORIGINS split into a list, ignoring blank entries."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()
