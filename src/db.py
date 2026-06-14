"""db.py — Database connection helper.

Centralizes how we connect to PostgreSQL so every script reads credentials
from the .env file instead of hardcoding them. Import get_engine() anywhere.
"""
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine

# Load variables from the .env file into the environment (once, at import time)
load_dotenv()


def get_connection_url() -> str:
    """Build a PostgreSQL connection URL from environment variables."""
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    name = os.getenv("DB_NAME")
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")

    # Fail fast with a clear message if anything is missing
    missing = [k for k, v in {
        "DB_NAME": name, "DB_USER": user, "DB_PASSWORD": password
    }.items() if not v]
    if missing:
        raise ValueError(
            f"Missing required env vars: {', '.join(missing)}. "
            f"Did you copy .env.example to .env and fill it in?"
        )

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"


def get_engine():
    """Return a SQLAlchemy engine connected to our database."""
    return create_engine(get_connection_url())
