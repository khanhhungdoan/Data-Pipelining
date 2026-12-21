"""Settings read from environment variables (and a local .env file, if present)."""

import os

from dotenv import load_dotenv

load_dotenv()


def database_url() -> str:
    """Return DATABASE_URL, or fail with a clear message if it is missing."""
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env for local work, "
            "or add it as a GitHub Actions secret."
        )
    return url
