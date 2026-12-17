"""Gemini REST API adapter with native interleaved parts, Files API TTL tracking, and SSE."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from typing import Any, AsyncIterator

import httpx

from core.assets import AssetStore
from core.ir import CompiledAssetPart, CompiledTextPart, CompiledTurn
from core.providers.base import ProviderResponse, UsageStats
from core.store import LabStore, RemoteFileRecord

GEMINI_API_BASE = "https://generativelanguage.googleapis.com"
GEMINI_FILES_TTL_SECONDS = 48 * 3600


def _map_role(role: str) -> str:
    if role == "assistant":
        return "model"
    return "user"


class GeminiAdapter:
    """Adapter for Gemini generateContent / streamGenerateContent REST APIs."""

    name = "gemini"

    def __init__(
        self,
        asset_store: AssetStore,
        lab_store: LabStore,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.asset_store = asset_store
        self.lab_store = lab_store
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout = httpx.Timeout(timeout_seconds)

    def _require_key(self) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        return self.api_key

    async def _upload_file_if_needed(
        self,
        client: httpx.AsyncClient,
        asset_id: str,
        rendition_profile: str,
    ) -> RemoteFileRecord:
        meta = self.asset_store.ensure_rendition(asset_id, rendition_profile)
        cached = self.lab_store.get_valid_remote_file(self.name, meta.rendition_sha256)
        if cached is not None:
            return cached

        api_key = self._require_key()
        data = self.asset_store.read_rendition_bytes(asset_id, rendition_profile)
        display_name = f"{meta.rendition_sha256[:16]}.jpg"

        # Resumable upload protocol (start -> upload)
        start_resp = await client.post(
            f"{GEMINI_API_BASE}/upload/v1beta/files",
            headers={
                "x-goog-api-key": api_key,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(data)),
                "X-Goog-Upload-Header-Content-Type": meta.rendition_mime,
                "Content-Type": "application/json",
            },
            json={"file": {"display_name": display_name}},
        )
        start_resp.raise_for_status()
        upload_url = start_resp.headers["X-Goog-Upload-URL"]

        upload_resp = await client.post(
            upload_url,
            headers={
                "Content-Length": str(len(data)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=data,
        )
        upload_resp.raise_for_status()
        file_info = upload_resp.json().get("file", {})
        uri = file_info["uri"]
        now = time.time()
        record = RemoteFileRecord(
            provider=self.name,
            rendition_sha256=meta.rendition_sha256,
            remote_uri=uri,
            mime_type=meta.rendition_mime,
            created_at=now,
            expires_at=now + GEMINI_FILES_TTL_SECONDS,
        )
        self.lab_store.put_remote_file(record)
        return record

    def build_request_body(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        rendition_profile: str = "max1568_rgb_q85_whitebg",
        use_files_api: bool = False,
        remote_uris: dict[str, RemoteFileRecord] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Serialize compiled turns into Gemini native contents[].parts JSON."""
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        for turn in compiled_turns:
            if turn.role == "system":
                for p in turn.parts:
                    if isinstance(p, CompiledTextPart):
                        system_texts.append(p.text)
                continue

            parts_json: list[dict[str, Any]] = []
            for p in turn.parts:
                if isinstance(p, CompiledTextPart):
                    parts_json.append({"text": p.text})
                elif isinstance(p, CompiledAssetPart):
                    if use_files_api and remote_uris and p.asset_id in remote_uris:
                        rec = remote_uris[p.asset_id]
                        parts_json.append(
                            {
                                "fileData": {
                                    "mimeType": rec.mime_type,
                                    "fileUri": rec.remote_uri,
                                }
                            }
                        )
                    else:
                        meta = self.asset_store.ensure_rendition(p.asset_id, rendition_profile)
                        raw_jpg = self.asset_store.read_rendition_bytes(p.asset_id, rendition_profile)
                        parts_json.append(
                            {
                                "inlineData": {
                                    "mimeType": meta.rendition_mime,
                                    "data": base64.b64encode(raw_jpg).decode("ascii"),
                                }
                            }
                        )
            contents.append({"role": _map_role(turn.role), "parts": parts_json})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_texts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        return body

    async def _resolve_remote_uris(
        self,
        client: httpx.AsyncClient,
        compiled_turns: list[CompiledTurn],
        rendition_profile: str,
    ) -> dict[str, RemoteFileRecord]:
        uris: dict[str, RemoteFileRecord] = {}
        seen: set[str] = set()
        for turn in compiled_turns:
            for p in turn.parts:
                if isinstance(p, CompiledAssetPart) and p.asset_id not in seen:
                    seen.add(p.asset_id)
                    uris[p.asset_id] = await self._upload_file_if_needed(
                        client, p.asset_id, rendition_profile
                    )
        return uris

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        chunks: list[str] = []
        for cand in payload.get("candidates", []):
            content = cand.get("content", {})
            for part in content.get("parts", []):
                if "text" in part:
                    chunks.append(part["text"])
        return "".join(chunks)

    @staticmethod
    def _extract_usage(payload: dict[str, Any]) -> UsageStats:
        u = payload.get("usageMetadata", {})
        return UsageStats(
            prompt_tokens=u.get("promptTokenCount"),
            candidates_tokens=u.get("candidatesTokenCount"),
            cached_tokens=u.get("cachedContentTokenCount"),
            total_tokens=u.get("totalTokenCount"),
        )

    async def generate(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        model: str = "gemini-4-hydrogen",
        rendition_profile: str = "max1568_rgb_q85_whitebg",
        use_files_api: bool = False,
        temperature: float = 0.0,
        max_retries: int = 3,
        client: httpx.AsyncClient | None = None,
    ) -> ProviderResponse:
        api_key = self._require_key()
        t0 = time.perf_counter()

        async def _send(_client: httpx.AsyncClient) -> ProviderResponse:
            remote_uris = (
                await self._resolve_remote_uris(_client, compiled_turns, rendition_profile)
                if use_files_api
                else None
            )
            body = self.build_request_body(
                compiled_turns,
                rendition_profile=rendition_profile,
                use_files_api=use_files_api,
                remote_uris=remote_uris,
                temperature=temperature,
            )
            url = f"{GEMINI_API_BASE}/v1beta/models/{model}:generateContent"

            for attempt in range(max_retries):
                resp = await _client.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json=body,
                )
                if resp.status_code == 429 and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return ProviderResponse(
                    text=self._extract_text(data),
                    usage=self._extract_usage(data),
                    ttft_ms=latency_ms,
                    total_latency_ms=latency_ms,
                    model=model,
                )
            raise RuntimeError("Unreachable retry loop exit.")

        if client is not None:
            return await _send(client)
        async with httpx.AsyncClient(timeout=self.timeout) as owned_client:
            return await _send(owned_client)

    async def stream(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        model: str = "gemini-4-hydrogen",
        rendition_profile: str = "max1568_rgb_q85_whitebg",
        use_files_api: bool = False,
        temperature: float = 0.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE event dicts: {'type': 'chunk'|'done', ...}."""
        api_key = self._require_key()
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        last_usage = UsageStats()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            remote_uris = (
                await self._resolve_remote_uris(client, compiled_turns, rendition_profile)
                if use_files_api
                else None
            )
            body = self.build_request_body(
                compiled_turns,
                rendition_profile=rendition_profile,
                use_files_api=use_files_api,
                remote_uris=remote_uris,
                temperature=temperature,
            )
            url = f"{GEMINI_API_BASE}/v1beta/models/{model}:streamGenerateContent"
            async with client.stream(
                "POST",
                url,
                params={"alt": "sse"},
                headers={"x-goog-api-key": api_key},
                json=body,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    text = self._extract_text(payload)
                    if payload.get("usageMetadata"):
                        last_usage = self._extract_usage(payload)
                    if text:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        yield {"type": "chunk", "text": text}

        total_ms = (time.perf_counter() - t0) * 1000.0
        yield {
            "type": "done",
            "usage": last_usage.model_dump(),
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "model": model,
        }
