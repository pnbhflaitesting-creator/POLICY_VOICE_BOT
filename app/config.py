"""Application configuration, loaded from environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Default to the latest, most capable Claude model. It is multimodal, so it can
# read policy text, photos, graphs, and PDFs directly.
MODEL = os.getenv("POLICY_BOT_MODEL", "claude-opus-5")

# Folder that policy files are loaded from (text, markdown, images, PDFs).
POLICY_DIR = BASE_DIR / os.getenv("POLICY_DIR", "policies")

# SQLite database file for user query history.
DB_PATH = BASE_DIR / os.getenv("POLICY_DB", "policy_bot.db")

MAX_TOKENS = int(os.getenv("POLICY_MAX_TOKENS", "2048"))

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
