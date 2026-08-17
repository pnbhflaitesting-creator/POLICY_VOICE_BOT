#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt

if [ ! -f ".env" ]; then
  echo "No .env found — copy .env.example to .env and add your ANTHROPIC_API_KEY."
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
