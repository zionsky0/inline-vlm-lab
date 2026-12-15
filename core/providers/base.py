"""Abstract provider adapter models."""

from __future__ import annotations

from typing import AsyncIterator, Protocol

from pydantic import BaseModel

from core.ir import CompiledTurn


class UsageStats(BaseModel):
    prompt_tokens: int | None = None
    candidates_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None


class ProviderResponse(BaseModel):
    text: str
    usage: UsageStats = UsageStats()
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0
    model: str


class ProviderAdapter(Protocol):
    name: str

    def build_request_body(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        rendition_profile: str,
        use_files_api: bool = False,
    ) -> dict: ...

    async def generate(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        model: str,
        rendition_profile: str,
        use_files_api: bool = False,
        temperature: float = 0.0,
    ) -> ProviderResponse: ...

    async def stream(
        self,
        compiled_turns: list[CompiledTurn],
        *,
        model: str,
        rendition_profile: str,
        use_files_api: bool = False,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]: ...
