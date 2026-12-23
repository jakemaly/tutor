"""Backend-only settings for an OpenAI-compatible chat endpoint."""

# Pydantic reads and validates environment settings; SecretStr masks credentials in reprs.
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read model connection details from the environment or repository .env file."""

    # Keeping this file backend-only prevents Vite from exposing credentials to the browser.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str | None = None  # Chat Completions API base URL.
    llm_model: str | None = None  # Provider's model or deployment name.
    llm_model_revision: str | None = None  # Recorded with each reply, e.g. an adapter commit.
    llm_api_key: SecretStr | None = None  # Optional when the endpoint needs no auth.

    searxng_url: str = ""  #
    web_search_max_results: int = 5  #
    web_tool_timeout_s: float = 10.0
    web_max_calls_per_answer: int = 3

    database_url: SecretStr | None = None
    azure_storage_account_url: str | None = None
    azure_storage_container: str | None = None
    azure_storage_sas: SecretStr | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str | None = None
    sentry_dsn: SecretStr | None = None

    # Older turns are summarized when the history exceeds this many (approximate) tokens.
    context_budget_tokens: int = 24000
    # Number of newest messages always sent verbatim when compacting.
    compaction_keep_recent: int = 6
    # Offer up to three one-tap follow-up prompts after each tutor reply.
    suggested_prompts_enabled: bool = True

    # Abuse limits. Admitted replies (including Regenerate) per guest per UTC day.
    chat_daily_limit: int = Field(default=250, ge=1)
    # Generations running at once across every backend instance (each guest may run one).
    chat_max_concurrent: int = Field(default=20, ge=1)
    chat_max_runtime_s: float = Field(default=180.0, gt=0)
    chat_max_output_tokens: int = Field(default=4096, ge=1)
    chat_max_request_bytes: int = Field(default=1_000_000, ge=1)
    chat_max_messages: int = Field(default=200, ge=1)

    # Signs guest credentials. Required on Vercel (shared by every instance); locally a random
    # per-process secret is used and /api/session re-signs existing guests after a restart.
    guest_session_secret: SecretStr | None = None
    # A credential must be renewed through /api/session this often before it can start chat.
    guest_session_ttl_s: int = Field(default=30 * 24 * 60 * 60, ge=60)

    # Version of the trial data-use notice shown to guests. Leave unset until the app shows one:
    # chats recorded without a version are never eligible for export.
    data_use_notice_version: str | None = None

    @property
    def model_configured(self) -> bool:
        """A URL and model are required before the backend can create a client."""
        return bool(self.llm_base_url and self.llm_model)
