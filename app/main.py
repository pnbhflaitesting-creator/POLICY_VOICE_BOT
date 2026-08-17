"""FastAPI app: voice policy bot API + static UI."""
import logging
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agent, config, database, policy, retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] policy-bot: %(message)s",
)
log = logging.getLogger("policy-bot")

app = FastAPI(title="Policy Voice Bot")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.on_event("startup")
def _startup() -> None:
    database.init_db()
    log.info("provider=%s model=%s", config.PROVIDER, config.MODEL)
    _reindex()
    if not config.active_key():
        log.warning("no API key for provider '%s' — answering will fail.",
                    config.PROVIDER)


def _reindex():
    """Load policy files and (re)build the retrieval index. Logs timing."""
    docs = policy.load_policies()
    t0 = time.time()
    status = retriever.build(policy.get_items())
    log.info("indexed %d document(s) -> %d chunk(s), %d always-included, "
             "embeddings=%s in %.1fs",
             len(docs), status["chunks"], status["always_included"],
             status["embeddings"], time.time() - t0)
    return status


@app.get("/api/config")
def config_info():
    return {
        "provider": config.PROVIDER,
        "model": config.MODEL,
        "key_configured": bool(config.active_key()),
        "retrieval": retriever.status(),
    }


class AskRequest(BaseModel):
    question: str
    session_id: str = "default"


@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    log.info("ask start: session=%s provider=%s model=%s q=%r",
             req.session_id, config.PROVIDER, config.MODEL, question[:120])
    t0 = time.time()
    try:
        history = database.recent_turns(req.session_id)
        answer_text = agent.answer(question, history)
    except RuntimeError as exc:  # config problem (e.g. missing API key)
        log.warning("ask config error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # upstream/API/network error — log full traceback
        log.error("ask failed after %.1fs: %s\n%s",
                  time.time() - t0, exc, traceback.format_exc())
        raise HTTPException(status_code=502, detail=f"Answering failed: {exc}")
    log.info("ask ok in %.1fs (%d chars)", time.time() - t0, len(answer_text))
    record = database.add_query(req.session_id, question, answer_text)
    return record


@app.get("/api/history")
def history(session_id: str = "default"):
    return database.get_history(session_id)


@app.delete("/api/history")
def clear(session_id: str = "default"):
    removed = database.clear_history(session_id)
    return {"removed": removed}


@app.get("/api/policy")
def policy_list():
    return {"documents": policy.get_docs()}


@app.post("/api/policy/reload")
def policy_reload():
    status = _reindex()
    return {"documents": policy.get_docs(), "retrieval": status}


@app.post("/api/policy/upload")
async def policy_upload(file: UploadFile = File(...)):
    if not policy.is_supported(file.filename):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Use .txt, .md, .pdf, .png, .jpg, .gif or .webp.",
        )
    config.POLICY_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.POLICY_DIR / Path(file.filename).name
    dest.write_bytes(await file.read())
    status = _reindex()
    return {"uploaded": dest.name, "documents": policy.get_docs(), "retrieval": status}


@app.get("/")
def index():
    # Never cache the HTML so UI changes always show on refresh.
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
