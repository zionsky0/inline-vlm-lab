"""FastAPI loopback BFF for inline-vlm-lab.

Run with:
    uv run uvicorn apps.server.main:app --host 127.0.0.1 --port 8787
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from core.assets import HEIF_AVAILABLE, AssetStore, AssetValidationError
from core.capabilities import validate_compiled_request
from core.compiler import compile_conversation
from core.ir import CompileConfig, CompiledAssetPart, Conversation
from core.providers.gemini import GeminiAdapter
from core.store import ExperimentRow, LabStore

DATA_ROOT = Path(os.environ.get("INLINE_VLM_DATA_DIR", "data"))
RUNS_DIR = Path(os.environ.get("INLINE_VLM_RUNS_DIR", "runs"))
UI_JSONL = RUNS_DIR / "ui_experiments.jsonl"
SERVER_TOKEN = os.environ.get("INLINE_VLM_TOKEN") or secrets.token_urlsafe(24)

asset_store = AssetStore(DATA_ROOT)
lab_store = LabStore(DATA_ROOT / "lab.db")
gemini_adapter = GeminiAdapter(asset_store, lab_store)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 60)
    print("inline-vlm-lab loopback server ready (127.0.0.1:8787)")
    print(f"Bearer token: {SERVER_TOKEN}")
    print(f"GEMINI_API_KEY configured: {bool(os.environ.get('GEMINI_API_KEY'))}")
    print("=" * 60 + "\n", flush=True)
    yield


app = FastAPI(title="inline-vlm-lab", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def require_token(
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    provided = None
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif token:
        provided = token.strip()
    if not provided or not secrets.compare_digest(provided, SERVER_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid or missing server token.")


class CompilePreviewRequest(BaseModel):
    conversation: Conversation
    compile_config: CompileConfig = Field(default_factory=CompileConfig)
    provider: str = "gemini"
    use_files_api: bool = False


class ChatStreamRequest(BaseModel):
    conversation: Conversation
    compile_config: CompileConfig = Field(default_factory=CompileConfig)
    provider: str = "gemini"
    model: str = "gemini-4-hydrogen"
    use_files_api: bool = False
    temperature: float = 0.0
    expected_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExportBundleRequest(BaseModel):
    conversation: Conversation
    bundle_name: str | None = None
    rendition_profile: str = "max1568_rgb_q85_whitebg"


def _collect_asset_stats(compiled_turns: list[Any], rendition_profile: str, provider: str):
    sizes: dict[str, int] = {}
    tokens: dict[str, int] = {}
    mimes: dict[str, str] = {}
    for turn in compiled_turns:
        for p in turn.parts:
            if isinstance(p, CompiledAssetPart) and p.asset_id not in sizes:
                meta = asset_store.ensure_rendition(p.asset_id, rendition_profile)
                sizes[p.asset_id] = meta.rendition_bytes
                tokens[p.asset_id] = meta.est_tokens_by_provider.get(provider, 0)
                mimes[p.asset_id] = meta.rendition_mime
    return sizes, tokens, mimes


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "provider": "gemini",
        "gemini_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "heif_available": HEIF_AVAILABLE,
    }


@app.post("/assets", dependencies=[Depends(require_token)])
async def upload_asset(
    file: UploadFile = File(...),
    rendition_profile: str = Query(default="max1568_rgb_q85_whitebg"),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        meta = asset_store.ingest_image_bytes(
            raw,
            filename=file.filename,
            content_type=file.content_type,
            rendition_profile=rendition_profile,
        )
    except AssetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    data = meta.model_dump(mode="json")
    data["thumb_url"] = f"/assets/{meta.asset_id}/thumb?profile={meta.rendition_profile}"
    return data


@app.get("/assets/exists", dependencies=[Depends(require_token)])
def asset_exists(asset_id: str = Query(...)) -> dict[str, Any]:
    return {"asset_id": asset_id, "exists": asset_store.exists(asset_id)}


@app.get("/assets/{asset_id}/thumb", dependencies=[Depends(require_token)])
def get_asset_thumb(
    asset_id: str,
    profile: str = Query(default="max1568_rgb_q85_whitebg"),
) -> FileResponse:
    if not asset_store.exists(asset_id):
        raise HTTPException(status_code=404, detail="Asset not found.")
    try:
        asset_store.ensure_rendition(asset_id, profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    path = asset_store.rendition_path(asset_id, profile)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


@app.post("/compile/preview", dependencies=[Depends(require_token)])
def compile_preview(req: CompilePreviewRequest) -> dict[str, Any]:
    compiled = compile_conversation(req.conversation, req.compile_config)
    try:
        sizes, tokens, mimes = _collect_asset_stats(
            compiled, req.compile_config.rendition_profile, req.provider
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    validation = validate_compiled_request(
        compiled,
        sizes,
        tokens,
        mimes,
        provider=req.provider,
        use_files_api=req.use_files_api,
    )
    return {
        "ir_hash": req.conversation.ir_hash(),
        "compile_config_hash": req.compile_config.config_hash(),
        "compiled_turns": [t.model_dump(mode="json") for t in compiled],
        "validation": validation.model_dump(mode="json"),
    }


@app.post("/chat/stream", dependencies=[Depends(require_token)])
async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    if req.provider != "gemini":
        raise HTTPException(status_code=400, detail=f"Unsupported provider '{req.provider}'.")

    compiled = compile_conversation(req.conversation, req.compile_config)
    try:
        sizes, tokens, mimes = _collect_asset_stats(
            compiled, req.compile_config.rendition_profile, req.provider
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    validation = validate_compiled_request(
        compiled,
        sizes,
        tokens,
        mimes,
        provider=req.provider,
        use_files_api=req.use_files_api,
    )
    if not validation.ok:
        raise HTTPException(status_code=400, detail={"validation": validation.model_dump(mode="json")})

    run_id = uuid.uuid4().hex[:12]
    perm_map: dict[str, str] = {}
    for t in compiled:
        perm_map.update(t.permutation_map)

    async def event_gen() -> AsyncIterator[str]:
        collected: list[str] = []
        yield f"data: {json.dumps({'type': 'meta', 'run_id': run_id, 'validation': validation.model_dump()})}\n\n"
        try:
            async for evt in gemini_adapter.stream(
                compiled,
                model=req.model,
                rendition_profile=req.compile_config.rendition_profile,
                use_files_api=req.use_files_api,
                temperature=req.temperature,
            ):
                if evt["type"] == "chunk":
                    collected.append(evt["text"])
                    yield f"data: {json.dumps(evt)}\n\n"
                elif evt["type"] == "done":
                    full_text = "".join(collected)
                    usage = evt["usage"]
                    exact = None
                    if req.expected_answer is not None:
                        exact = req.expected_answer.strip().lower() in full_text.strip().lower()
                    row = ExperimentRow(
                        run_id=run_id,
                        sample_id=str(req.metadata.get("suite_id") or "") or None,
                        ir_hash=req.conversation.ir_hash(),
                        compile_config=req.compile_config.model_dump(mode="json"),
                        compile_config_hash=req.compile_config.config_hash(),
                        provider=req.provider,
                        model=req.model,
                        prompt_tokens=usage.get("prompt_tokens"),
                        candidates_tokens=usage.get("candidates_tokens"),
                        cached_tokens=usage.get("cached_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        ttft_ms=evt.get("ttft_ms"),
                        total_latency_ms=evt.get("total_latency_ms"),
                        raw_output=full_text,
                        expected_answer=req.expected_answer,
                        exact_match=exact,
                        permutation_map=perm_map,
                        metadata=req.metadata,
                    )
                    lab_store.log_experiment(row, jsonl_path=UI_JSONL)
                    yield f"data: {json.dumps(evt)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/runs", dependencies=[Depends(require_token)])
def list_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    return {"runs": lab_store.list_recent_runs(limit=limit)}


@app.get("/runs/export", dependencies=[Depends(require_token)])
def export_runs_jsonl() -> FileResponse:
    if not UI_JSONL.is_file():
        UI_JSONL.parent.mkdir(parents=True, exist_ok=True)
        UI_JSONL.write_text("", encoding="utf-8")
    return FileResponse(
        UI_JSONL,
        media_type="application/x-ndjson",
        filename="inline_vlm_experiments.jsonl",
    )


@app.post("/export/bundle", dependencies=[Depends(require_token)])
def export_bundle(req: ExportBundleRequest) -> dict[str, Any]:
    bundle_id = req.bundle_name or f"bundle_{uuid.uuid4().hex[:8]}"
    # Sanitize bundle name to single safe path segment
    safe_name = "".join(ch for ch in bundle_id if ch.isalnum() or ch in ("-", "_")) or "bundle"
    out_dir = RUNS_DIR / "exports" / safe_name
    rend_out = out_dir / "renditions"
    rend_out.mkdir(parents=True, exist_ok=True)

    asset_ids: set[str] = set()
    for turn in req.conversation.turns:
        for p in turn.parts:
            if p.type == "asset":
                asset_ids.add(p.asset_id)

    for aid in sorted(asset_ids):
        if not asset_store.exists(aid):
            raise HTTPException(status_code=404, detail=f"Asset not found: {aid}")
        asset_store.ensure_rendition(aid, req.rendition_profile)
        src = asset_store.rendition_path(aid, req.rendition_profile)
        shutil.copy2(src, rend_out / src.name)

    dataset_file = out_dir / "dataset.jsonl"
    record = {
        "sample_id": safe_name,
        "conversation": req.conversation.model_dump(mode="json"),
        "rendition_profile": req.rendition_profile,
    }
    dataset_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(out_dir),
        "dataset_jsonl": str(dataset_file),
        "rendition_count": len(asset_ids),
    }
