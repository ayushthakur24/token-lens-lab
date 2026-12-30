"""Provider-agnostic runtime settings loaded from environment / .env."""

from functools import lru_cache  # Caches the Settings object so .env is parsed only once per process.

from pydantic import Field  # Supplies defaults, validation rules, and metadata descriptions.
from pydantic_settings import BaseSettings, SettingsConfigDict  # Auto-loads env vars and .env files.


# We centralize all runtime configuration in a single typed Pydantic model instead
# of scattering os.getenv() calls across every lab script. That gives us automatic
# type coercion, validation at startup, and easy overrides inside unit tests or CLI
# runs without mutating global environment variables.
class Settings(BaseSettings):
    """Configuration for local Ollama experiments."""

    # Tell pydantic-settings to read a local ".env" file using UTF-8 and ignore
    # any unrelated environment variables so other tools' env vars do not break startup.
    model_config = SettingsConfigDict(
        env_file=".env",  # Local override file (copied from .env.example, never committed).
        env_file_encoding="utf-8",  # Explicit UTF-8 avoids Windows default codepage surprises.
        extra="ignore",  # Skip unknown keys in the environment or .env file.
    )

    # Localhost endpoint for the Ollama daemon. Keeping this configurable makes it
    # easy to point the same lab scripts at a remote GPU box or a mock server.
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",  # Standard Ollama REST API port.
        description="Base URL for the local Ollama HTTP server.",  # Self-documenting schema field.
    )

    # Default model tag used when --model is omitted on the CLI. We pick a small
    # local model that runs comfortably on laptops while still supporting logprobs
    # and grammar-constrained JSON output.
    ollama_model: str = Field(
        default="llama3.2:3b",  # Matches the model already pulled locally.
        description="Default Ollama model tag (e.g. llama3.2:3b, qwen2.5:0.5b).",  # Examples for users.
    )

    # Generous HTTP timeout because the first request to Ollama loads model weights
    # from disk into RAM/VRAM (cold start), which can easily take 30-60 seconds.
    request_timeout_seconds: float = Field(
        default=120.0,  # Two minutes covers cold starts on CPU or smaller GPUs.
        gt=0,  # Guardrail: zero or negative timeouts are invalid.
        description="HTTP request timeout in seconds.",  # Explains unit clearly.
    )


# Caching avoids re-reading disk on every client construction. If tests need custom
# values, they construct Settings(...) directly and pass it into OllamaClient.
@lru_cache(maxsize=1)  # Store exactly one default Settings instance in memory.
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()  # Instantiate and validate from env / .env on first call.
