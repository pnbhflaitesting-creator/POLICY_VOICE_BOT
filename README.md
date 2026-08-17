# 🎙️ Policy Voice Bot

A voice-driven assistant that answers questions **based only on the policy documents you give it**,
and **stores every user query** in a per-session history.

The policy can be **anything Claude can read** — plain text, markdown, PDFs, and
images such as **photos, charts, and graphs**. There is no separate OCR or
parsing step: the bot sends the documents to a multimodal Claude model, which
reads text and figures directly.

## Features

- 🎤 **Voice in** — ask questions by speaking (browser speech-to-text).
- 🔊 **Voice out** — answers are read aloud (browser text-to-speech).
- ⌨️ **Type fallback** — works without a mic too.
- 📄 **Multimodal policy** — text, markdown, PDF, and image files (graphs/photos).
- 🧠 **Grounded answers** — the bot answers only from the policy and says so when
  something is not covered.
- 🗂️ **Query history** — every question and answer is saved in SQLite, per session.

## Architecture

```
Browser (Web Speech API: STT + TTS, mic UI)
        │  POST /api/ask  { question, session_id }
        ▼
FastAPI  ──►  agent.py  ──►  Claude (multimodal)   ← reads policy text + images + PDFs
   │                                 ▲
   │                                 │ content blocks
   ├──►  policy.py  (loads policies/ folder → cached blocks)
   └──►  database.py (SQLite: query_history)
```

- **Backend:** Python + FastAPI (`app/`)
- **Model:** Claude (`claude-opus-5` by default — multimodal, reads figures/graphs)
- **Voice:** the browser's built-in Web Speech API (no extra API keys)
- **Storage:** SQLite (`policy_bot.db`)

## Quick start

1. **Add your policy files** to the `policies/` folder (a sample is included).
   Any mix of `.md`, `.txt`, `.pdf`, `.png`, `.jpg`, `.gif`, `.webp` works.

2. **Set your API key:**
   ```bash
   cp .env.example .env
   # edit .env and set ANTHROPIC_API_KEY=sk-ant-...
   ```
   Get a key at <https://console.anthropic.com/>.

3. **Run it:**
   ```bash
   ./run.sh
   # or manually:
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```

4. Open <http://localhost:8000>, tap the 🎤 mic, and ask a question.

> **Mic note:** browser speech recognition works in Chrome/Edge and needs
> `localhost` or HTTPS. If your browser doesn't support it, the typed input still
> works, and answers are still spoken aloud.

## API

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `POST` | `/api/ask` | `{question, session_id}` → answer (and saves to history) |
| `GET`  | `/api/history?session_id=` | full query history for a session |
| `DELETE` | `/api/history?session_id=` | clear a session's history |
| `GET`  | `/api/policy` | list loaded policy documents |
| `POST` | `/api/policy/reload` | rescan the `policies/` folder |
| `POST` | `/api/policy/upload` | upload a new policy file (multipart `file`) |

## Configuration (`.env`)

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `ANTHROPIC_API_KEY` | — | your Claude API key (required) |
| `POLICY_BOT_MODEL` | `claude-opus-5` | Claude model to use |
| `POLICY_DIR` | `policies` | folder to load policy files from |
| `POLICY_DB` | `policy_bot.db` | SQLite file for query history |
| `POLICY_MAX_TOKENS` | `2048` | max answer length |

## Notes

- The policy documents are sent as a **prompt-cached** prefix, so repeated
  questions against the same policy are fast and cheap.
- History is scoped by `session_id` (stored per browser in `localStorage`), so
  each user keeps their own conversation and query log.
