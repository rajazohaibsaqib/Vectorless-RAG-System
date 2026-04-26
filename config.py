"""
config.py
---------
Centralised configuration — loads API keys from .env and exposes constants.
"""

import os
from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY: str | None = os.getenv("PAGEINDEX_API_KEY")
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")

# Default OpenAI model used for tree search and answer generation
DEFAULT_MODEL: str = "gpt-4o"

# Seconds between status-poll requests while the tree index is being built
POLL_INTERVAL: int = 5
