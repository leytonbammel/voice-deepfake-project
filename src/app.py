"""FastAPI web application for deepfake-resistant voice authentication.

Launch locally from voice-auth/:
  uvicorn src.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.auth import VoiceAuthenticator
from src.preprocess import AudioValidationError
from src.verifier import (
    MAX_ENROLL_CLIPS,
    MIN_ENROLL_CLIPS,
    UserExistsError,
    sanitize_username,
)

warnings.filterwarnings("ignore")
logging.getLogger("speechbrain").setLevel(logging.ERROR)
logging.getLogger("fairseq").setLevel(logging.ERROR)

logger = logging.getLogger("voice_auth")
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB per uploaded file
_UPLOAD_CHUNK_BYTES = 64 * 1024


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "allow_liveness_bypass", None) is None:
        app.state.allow_liveness_bypass = _env_flag("VOICE_AUTH_ALLOW_LIVENESS_BYPASS", default=False)
    if getattr(app.state, "auth", None) is None:
        app.state.auth = VoiceAuthenticator(device="cpu")
    yield


app = FastAPI(
    title="Deepfake-Resistant Voice Authentication",
    version="0.2.0",
    lifespan=lifespan,
)
app.state.allow_liveness_bypass = _env_flag("VOICE_AUTH_ALLOW_LIVENESS_BYPASS", default=False)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def is_liveness_bypass_allowed(request: Request) -> bool:
    return bool(getattr(request.app.state, "allow_liveness_bypass", False))


def get_auth(request: Request) -> VoiceAuthenticator:
    auth = getattr(request.app.state, "auth", None)
    if auth is None:
        auth = VoiceAuthenticator(device="cpu")
        request.app.state.auth = auth
    return auth


async def _read_upload_limited(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file in bounded chunks so large payloads are never buffered unboundedly."""
    name = upload.filename or "audio"
    limit_mb = max_bytes // (1024 * 1024)
    declared_size = getattr(upload, "size", None)
    if declared_size is not None and declared_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file '{name}' exceeds the {limit_mb} MB size limit.",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file '{name}' exceeds the {limit_mb} MB size limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    raw_msg = str(exc).strip()
    first_line = raw_msg.splitlines()[0] if raw_msg else exc.__class__.__name__
    if len(first_line) > 160:
        first_line = first_line[:157] + "..."
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal error: {first_line}"},
    )


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request):
    info = dict(get_auth(request).info())
    info["liveness_bypass_allowed"] = is_liveness_bypass_allowed(request)
    return info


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
    files: Optional[List[UploadFile]] = File(default=None),
    overwrite: bool = Form(False),
):
    auth = get_auth(request)
    try:
        _, display = sanitize_username(username)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    upload_list = files or []
    if len(upload_list) < MIN_ENROLL_CLIPS or len(upload_list) > MAX_ENROLL_CLIPS:
        raise HTTPException(
            status_code=400,
            detail=f"Enrollment requires between {MIN_ENROLL_CLIPS} and {MAX_ENROLL_CLIPS} audio clips (got {len(upload_list)}).",
        )

    if not overwrite and auth.verifier.user_exists(username):
        raise HTTPException(
            status_code=409,
            detail=f"User '{display}' is already enrolled. Confirm overwrite to replace the existing voice template.",
        )

    payloads = [await _read_upload_limited(f) for f in upload_list]
    try:
        result = await run_in_threadpool(
            auth.enroll_user,
            username,
            payloads,
            MIN_ENROLL_CLIPS,
            MAX_ENROLL_CLIPS,
            overwrite,
        )
    except UserExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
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
    if not enforce_liveness and not is_liveness_bypass_allowed(request):
        raise HTTPException(
            status_code=403,
            detail=(
                "Client-side liveness bypass is disabled on this server. "
                "Speak the active random challenge phrase with enforce_liveness=true."
            ),
        )

    auth = get_auth(request)
    try:
        sanitize_username(username)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not auth.verifier.user_exists(username):
        raise HTTPException(status_code=404, detail=f"User '{username}' is not enrolled.")

    payload = await _read_upload_limited(file)

    try:
        if enforce_liveness:
            expected_phrase = auth.challenges.consume(challenge_id)
        else:
            expected_phrase = auth.challenges.peek(challenge_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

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
