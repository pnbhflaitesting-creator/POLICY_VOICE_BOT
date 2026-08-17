"""Application configuration, loaded from environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Which LLM provider to use: "anthropic", "openai", or "gemini".
PROVIDER = os.getenv("POLICY_BOT_PROVIDER", "anthropic").lower()

# Sensible multimodal default model per provider (all read text + images + PDFs).
_DEFAULT_MODELS = {
    "anthropic": "claude-opus-5",
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-flash",
}

# Explicit override wins; otherwise use the provider's default model.
MODEL = os.getenv("POLICY_BOT_MODEL") or _DEFAULT_MODELS.get(PROVIDER, "")

# API keys (only the one for the active provider is required).
_KEYS = {
    "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
    "openai": os.getenv("OPENAI_API_KEY", ""),
    "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
}


def provider_key(provider: str) -> str:
    return _KEYS.get(provider.lower(), "")


def active_key() -> str:
    return provider_key(PROVIDER)


# Folder that policy files are loaded from (text, markdown, images, PDFs).
POLICY_DIR = BASE_DIR / os.getenv("POLICY_DIR", "policies")

# SQLite database file for user query history.
DB_PATH = BASE_DIR / os.getenv("POLICY_DB", "policy_bot.db")

MAX_TOKENS = int(os.getenv("POLICY_MAX_TOKENS", "2048"))

# --- Retrieval (RAG) settings ---
# Which embedder to use for matching questions to policy chunks:
#   tfidf  -> pure-Python, no extra API calls (default; fast + reliable)
#   openai -> semantic embeddings via OPENAI_API_KEY
#   gemini -> semantic embeddings via GEMINI_API_KEY
#   auto   -> openai/gemini if a key exists, else tfidf
EMBEDDINGS = os.getenv("POLICY_BOT_EMBEDDINGS", "tfidf").lower()
TOP_K = int(os.getenv("POLICY_BOT_TOP_K", "6"))
CHUNK_SIZE = int(os.getenv("POLICY_BOT_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("POLICY_BOT_CHUNK_OVERLAP", "200"))

SYSTEM_PROMPT = (
    "You are a helpful policy assistant. You answer questions strictly based on "
    "the policy documents provided to you. The policy may include text, tables, "
    "photos, charts, and graphs — read all of them carefully, including any "
    "figures.\n\n"
    "Rules:\n"
    "- Answer only from the provided policy. Do not invent rules that are not there.\n"
    "- If the policy does not cover the question, say so plainly and suggest who "
    "the user might contact.\n"
    "- Keep answers concise and spoken-friendly: this will be read aloud, so use "
    "short sentences and avoid tables, markdown symbols, or bullet characters.\n"
    "- When a number, limit, or deadline comes from a chart or figure, state it "
    "clearly and mention it came from the figure."
)
