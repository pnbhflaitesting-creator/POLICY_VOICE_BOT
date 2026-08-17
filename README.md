# 🎙️ Policy Voice Bot

A voice-driven assistant that answers questions **based only on the policy documents you give it**,
and **stores every user query** in a per-session history.

The policy can be **anything the model can read** — plain text, markdown, PDFs, and
images such as **photos, charts, and graphs**. There is no separate OCR or
parsing step: the bot sends the documents to a multimodal model, which reads
text and figures directly.

**Bring your own LLM:** the bot works with **Claude (Anthropic)**, **OpenAI**, or
**Gemini** — pick whichever you have a key for by setting `POLICY_BOT_PROVIDER`.

## Features

- 🎤 **Voice in** — ask questions by speaking (browser speech-to-text).
- 🔊 **Voice out** — answers are read aloud (browser text-to-speech).
- ⌨️ **Type fallback** — works without a mic too.
- 📄 **Multimodal policy** — text, markdown, PDF, and image files (graphs/photos).
- 🧠 **Grounded answers** — the bot answers only from the policy and says so when
  something is not covered.
- 🗂️ **Query history** — every question and answer is saved in SQLite, per session.

## Architecture

Documents are **indexed once** (chunked + embedded). Each question retrieves only
the most relevant chunks, so the LLM gets a small, fast payload instead of the
whole policy every time.

```
Browser (Web Speech API: STT + TTS, mic UI)
        │  POST /api/ask  { question, session_id }
        ▼
FastAPI ─► agent.py ─► retriever (top-K chunks) ─► LLM (Claude/OpenAI/Gemini)
   │                        ▲                              ▲
   │                        │ vectors                      │ small context + images
   │        ┌───────────────┴───────────────┐
   │        │ startup / upload:              │
   │        │ policy.py → chunking.py →      │
   │        │ embeddings.py → retriever index│
   │        └────────────────────────────────┘
   └──► database.py (SQLite: query_history)
```

**Why RAG:** sending a full PDF (as base64) on every question is slow and can
time out. Instead the bot extracts + chunks the text once, and per question sends
only the top-K matching chunks. Charts/photos (and scanned PDFs with no text) are
included directly so multimodal answers still work.

- **Backend:** Python + FastAPI (`app/`)
- **Model:** pluggable — Claude / OpenAI / Gemini via a thin adapter (`app/providers/`)
- **Voice:** the browser's built-in Web Speech API (no extra API keys)
- **Storage:** SQLite (`policy_bot.db`)

### Choosing a provider

Set two values in `.env`:

```bash
POLICY_BOT_PROVIDER=gemini      # anthropic | openai | gemini
GEMINI_API_KEY=...              # the key for the provider you chose
```

| Provider | Env var | Default model | Get a key |
| -------- | ------- | ------------- | --------- |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5` | <https://console.anthropic.com/> |
| `openai` | `OPENAI_API_KEY` | `gpt-4o` | <https://platform.openai.com/api-keys> |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-2.5-flash` | <https://aistudio.google.com/apikey> |

Override the model with `POLICY_BOT_MODEL` if you want a different one (e.g.
`gpt-4o-mini`, `gemini-2.0-flash`, `claude-sonnet-5`). All three defaults are
multimodal and read text, images, and PDFs. The active provider/model is shown
in the app header and at `GET /api/config`.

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
