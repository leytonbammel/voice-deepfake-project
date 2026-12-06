"""FastAPI web application for deepfake-resistant voice authentication.

Launch locally from voice-auth/:
  uvicorn src.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.auth import VoiceAuthenticator
from src.preprocess import AudioValidationError

warnings.filterwarnings("ignore")
logging.getLogger("speechbrain").setLevel(logging.ERROR)
logging.getLogger("fairseq").setLevel(logging.ERROR)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "auth", None) is None:
        app.state.auth = VoiceAuthenticator(device="cpu")
    yield


app = FastAPI(
    title="Deepfake-Resistant Voice Authentication",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_auth(request: Request) -> VoiceAuthenticator:
    auth = getattr(request.app.state, "auth", None)
    if auth is None:
        auth = VoiceAuthenticator(device="cpu")
        request.app.state.auth = auth
    return auth


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request):
    return get_auth(request).info()


@app.get("/api/users")
async def list_users(request: Request):
    auth = get_auth(request)
    return {"users": auth.verifier.list_users()}


@app.delete("/api/users/{username}")
async def delete_user(username: str, request: Request):
    auth = get_auth(request)
    try:
        removed = auth.verifier.delete_user(username)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail=f"User '{username}' not found.")
    return {"deleted": username}


@app.get("/api/challenge")
async def create_challenge(request: Request):
    return get_auth(request).challenges.create(num_words=5)


@app.post("/api/enroll")
async def enroll_user(
    request: Request,
    username: str = Form(...),
    files: List[UploadFile] = File(...),
):
    auth = get_auth(request)
    payloads = [await f.read() for f in files]
    try:
        result = await run_in_threadpool(auth.enroll_user, username, payloads, 2)
    except (AudioValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@app.post("/api/login")
async def login_user(
    request: Request,
    username: str = Form(...),
    file: UploadFile = File(...),
    challenge_id: Optional[str] = Form(None),
    enforce_liveness: bool = Form(True),
):
    auth = get_auth(request)
    if not auth.verifier.user_exists(username):
        raise HTTPException(status_code=404, detail=f"User '{username}' is not enrolled.")

    try:
        if enforce_liveness:
            expected_phrase = auth.challenges.consume(challenge_id)
        else:
            expected_phrase = auth.challenges.peek(challenge_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = await file.read()
    try:
        result = await run_in_threadpool(
            auth.authenticate,
            username,
            payload,
            expected_phrase,
            enforce_liveness,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (AudioValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result
