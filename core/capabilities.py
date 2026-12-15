"""Provider capability profiles, vision token estimates, and pre-flight validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, Field

from core.ir import CompiledAssetPart, CompiledTurn


@dataclass(frozen=True)
class ProviderCapabilities:
    name: str
    max_inline_request_bytes: int
    max_single_image_bytes: int
    max_images_per_request: int
    supported_mimes: frozenset[str]
    supports_files_api: bool = False
    files_api_ttl_hours: int = 0


GEMINI_CAPS = ProviderCapabilities(
    name="gemini",
    max_inline_request_bytes=100 * 1024 * 1024,
    max_single_image_bytes=20 * 1024 * 1024,
    max_images_per_request=3000,
    supported_mimes=frozenset({"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}),
    supports_files_api=True,
    files_api_ttl_hours=48,
)

PROVIDER_CAPABILITIES: dict[str, ProviderCapabilities] = {
    "gemini": GEMINI_CAPS,
}


def estimate_gemini_image_tokens(width: int, height: int) -> int:
    """Estimate Gemini image tokens using 768x768 tiling at 258 tokens per tile."""
    if width <= 0 or height <= 0:
        return 0
    if width <= 384 and height <= 384:
        return 258
    tiles_w = math.ceil(width / 768)
    tiles_h = math.ceil(height / 768)
    return tiles_w * tiles_h * 258


def estimate_openai_image_tokens(width: int, height: int) -> int:
    """Rough estimate using 32x32 patch math capped at typical budget."""
    if width <= 0 or height <= 0:
        return 0
    return math.ceil(width / 32) * math.ceil(height / 32)


def estimate_anthropic_image_tokens(width: int, height: int) -> int:
    """Rough estimate using 28x28 patch math capped at 1568px longest edge."""
    if width <= 0 or height <= 0:
        return 0
    scale = min(1.0, 1568 / max(width, height))
    w = max(1, int(width * scale))
    h = max(1, int(height * scale))
    return math.ceil((w * h) / (28 * 28))


def estimate_tokens_by_provider(width: int, height: int) -> dict[str, int]:
    return {
        "gemini": estimate_gemini_image_tokens(width, height),
        "openai": estimate_openai_image_tokens(width, height),
        "anthropic": estimate_anthropic_image_tokens(width, height),
    }


class ValidationResult(BaseModel):
    ok: bool
    provider: str
    image_count: int
    total_bytes: int
    estimated_tokens: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def validate_compiled_request(
    compiled_turns: list[CompiledTurn],
    asset_sizes: dict[str, int],
    asset_tokens: dict[str, int],
    asset_mimes: dict[str, str],
    *,
    provider: str = "gemini",
    use_files_api: bool = False,
) -> ValidationResult:
    """Pre-flight check before dispatching a compiled request."""
    caps = PROVIDER_CAPABILITIES.get(provider)
    if caps is None:
        return ValidationResult(
            ok=False,
            provider=provider,
            image_count=0,
            total_bytes=0,
            estimated_tokens=0,
            errors=[f"Unknown provider: {provider}"],
        )

    errors: list[str] = []
    warnings: list[str] = []
    image_count = 0
    total_bytes = 0
    est_tokens = 0

    for turn in compiled_turns:
        for part in turn.parts:
            if not isinstance(part, CompiledAssetPart):
                continue
            image_count += 1
            size = asset_sizes.get(part.asset_id, 0)
            toks = asset_tokens.get(part.asset_id, 0)
            mime = asset_mimes.get(part.asset_id, "image/jpeg")

            total_bytes += size
            est_tokens += toks

            if mime not in caps.supported_mimes:
                errors.append(f"Asset {part.asset_id[:8]} has unsupported MIME '{mime}' for {provider}.")
            if size > caps.max_single_image_bytes:
                errors.append(
                    f"Asset {part.asset_id[:8]} exceeds per-image limit "
                    f"({size} > {caps.max_single_image_bytes} bytes)."
                )

    if image_count > caps.max_images_per_request:
        errors.append(f"Image count {image_count} exceeds {provider} limit ({caps.max_images_per_request}).")

    if not use_files_api and total_bytes > caps.max_inline_request_bytes:
        errors.append(
            f"Total inline payload {total_bytes} exceeds {provider} limit "
            f"({caps.max_inline_request_bytes} bytes). Enable Files API."
        )
    elif not use_files_api and total_bytes > int(caps.max_inline_request_bytes * 0.75):
        warnings.append(
            f"Inline payload is above 75% of {provider} request cap ({total_bytes / (1024*1024):.1f} MB)."
        )

    return ValidationResult(
        ok=len(errors) == 0,
        provider=provider,
        image_count=image_count,
        total_bytes=total_bytes,
        estimated_tokens=est_tokens,
        errors=errors,
        warnings=warnings,
    )
