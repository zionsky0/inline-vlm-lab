"""Deterministic two-tier asset store with EXIF stripping and pixel-bomb guards."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from core.capabilities import estimate_tokens_by_provider

# Guard against decompression bombs before decoding pixel buffers
MAX_IMAGE_PIXELS = 40_000_000
MAX_RAW_UPLOAD_BYTES = 50 * 1024 * 1024
EXTREME_ASPECT_RATIO = 4.0

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Optional HEIF support
try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

_PROFILE_RE = re.compile(r"^max(\d+)_rgb_q(\d+)_whitebg$")


@dataclass(frozen=True)
class RenditionProfile:
    name: str
    max_edge: int
    quality: int


def parse_rendition_profile(name: str) -> RenditionProfile:
    m = _PROFILE_RE.match(name)
    if not m:
        raise ValueError(
            f"Unsupported rendition_profile '{name}'. Expected format: max<px>_rgb_q<1-100>_whitebg"
        )
    max_edge = int(m.group(1))
    quality = int(m.group(2))
    if not (64 <= max_edge <= 8192):
        raise ValueError(f"max_edge out of range: {max_edge}")
    if not (1 <= quality <= 100):
        raise ValueError(f"quality out of range: {quality}")
    return RenditionProfile(name=name, max_edge=max_edge, quality=quality)


class AssetMetadata(BaseModel):
    asset_id: str
    filename: str | None = None
    modality: str = "image"
    raw_mime: str
    raw_bytes: int
    rendition_profile: str
    rendition_sha256: str
    rendition_mime: str = "image/jpeg"
    rendition_bytes: int
    width: int
    height: int
    original_width: int
    original_height: int
    is_animated: bool = False
    warnings: list[str] = Field(default_factory=list)
    est_tokens_by_provider: dict[str, int] = Field(default_factory=dict)


class AssetValidationError(ValueError):
    """Raised when an uploaded asset violates safety or format rules."""


def _is_svg(raw_bytes: bytes, content_type: str | None, filename: str | None) -> bool:
    ct = (content_type or "").lower()
    fn = (filename or "").lower()
    if "svg" in ct or fn.endswith(".svg") or fn.endswith(".svgz"):
        return True
    head = raw_bytes[:1024].lstrip().lower()
    if head.startswith(b"<svg"):
        return True
    if head.startswith(b"<?xml") and b"<svg" in head:
        return True
    return False


def _is_heif(raw_bytes: bytes, content_type: str | None, filename: str | None) -> bool:
    ct = (content_type or "").lower()
    fn = (filename or "").lower()
    if "heic" in ct or "heif" in ct or fn.endswith((".heic", ".heif")):
        return True
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        brand = raw_bytes[8:12].lower()
        if brand in {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}:
            return True
    return False


def _composite_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


class AssetStore:
    """Two-tier immutable raw store + deterministic versioned renditions."""

    def __init__(self, root: Path | str = "data") -> None:
        self.root = Path(root)
        self.raw_dir = self.root / "raw"
        self.rendition_dir = self.root / "renditions"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.rendition_dir.mkdir(parents=True, exist_ok=True)

    def raw_path(self, asset_id: str) -> Path:
        return self.raw_dir / asset_id

    def rendition_path(self, asset_id: str, profile_name: str) -> Path:
        return self.rendition_dir / f"{asset_id}_{profile_name}.jpg"

    def exists(self, asset_id: str) -> bool:
        if not re.fullmatch(r"[0-9a-f]{64}", asset_id):
            return False
        return self.raw_path(asset_id).is_file()

    def ingest_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        rendition_profile: str = "max1568_rgb_q85_whitebg",
    ) -> AssetMetadata:
        if not raw_bytes:
            raise AssetValidationError("Empty file upload.")
        if len(raw_bytes) > MAX_RAW_UPLOAD_BYTES:
            raise AssetValidationError(
                f"File exceeds max raw upload size ({len(raw_bytes)} > {MAX_RAW_UPLOAD_BYTES} bytes)."
            )
        if _is_svg(raw_bytes, content_type, filename):
            raise AssetValidationError("SVG uploads are blocked for security reasons.")
        if _is_heif(raw_bytes, content_type, filename) and not HEIF_AVAILABLE:
            raise AssetValidationError(
                "HEIC/HEIF upload requires optional dependency 'pillow-heif' (install with: uv sync --extra heif)."
            )

        # Validate header dimensions before loading pixel buffer
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                orig_w, orig_h = probe.size
                raw_fmt = (probe.format or "UNKNOWN").upper()
                is_animated = bool(getattr(probe, "is_animated", False))
                if orig_w <= 0 or orig_h <= 0:
                    raise AssetValidationError("Invalid image dimensions.")
                if orig_w * orig_h > MAX_IMAGE_PIXELS:
                    raise AssetValidationError(
                        f"Image exceeds max allowed pixel count ({orig_w * orig_h} > {MAX_IMAGE_PIXELS})."
                    )
        except AssetValidationError:
            raise
        except Image.DecompressionBombError as exc:
            raise AssetValidationError(f"Decompression bomb rejected: {exc}") from exc
        except Exception as exc:
            raise AssetValidationError(f"Unreadable or unsupported image file: {exc}") from exc

        asset_id = hashlib.sha256(raw_bytes).hexdigest()
        raw_file = self.raw_path(asset_id)
        if not raw_file.exists():
            raw_file.write_bytes(raw_bytes)

        meta = self.ensure_rendition(
            asset_id,
            rendition_profile,
            filename=filename,
            raw_mime=content_type or f"image/{raw_fmt.lower()}",
        )
        return meta

    def ensure_rendition(
        self,
        asset_id: str,
        rendition_profile: str = "max1568_rgb_q85_whitebg",
        *,
        filename: str | None = None,
        raw_mime: str | None = None,
    ) -> AssetMetadata:
        if not self.exists(asset_id):
            raise FileNotFoundError(f"Unknown asset_id: {asset_id}")

        profile = parse_rendition_profile(rendition_profile)
        raw_bytes = self.raw_path(asset_id).read_bytes()
        rend_file = self.rendition_path(asset_id, profile.name)
        warnings: list[str] = []

        with Image.open(io.BytesIO(raw_bytes)) as img:
            raw_fmt = (img.format or "UNKNOWN").upper()
            is_animated = bool(getattr(img, "is_animated", False))
            if is_animated:
                warnings.append("Animated image detected; only frame 0 is rendered into the rendition.")

            # Apply EXIF orientation into pixels and drop metadata
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size

            aspect = max(orig_w, orig_h) / max(1, min(orig_w, orig_h))
            if aspect > EXTREME_ASPECT_RATIO:
                warnings.append(
                    f"Extreme aspect ratio ({orig_w}x{orig_h}, {aspect:.1f}:1); "
                    "downscaling longest edge may reduce text readability."
                )

            if rend_file.is_file():
                rend_bytes = rend_file.read_bytes()
                with Image.open(io.BytesIO(rend_bytes)) as r_img:
                    rend_w, rend_h = r_img.size
            else:
                rgb = _composite_white(img)
                if max(rgb.size) > profile.max_edge:
                    rgb.thumbnail((profile.max_edge, profile.max_edge), Image.Resampling.LANCZOS)
                rend_w, rend_h = rgb.size
                buf = io.BytesIO()
                # Explicitly omit exif/icc_profile for zero metadata leakage & determinism
                rgb.save(
                    buf,
                    format="JPEG",
                    quality=profile.quality,
                    optimize=False,
                    progressive=False,
                )
                rend_bytes = buf.getvalue()
                rend_file.write_bytes(rend_bytes)

        rend_sha = hashlib.sha256(rend_bytes).hexdigest()
        return AssetMetadata(
            asset_id=asset_id,
            filename=filename,
            modality="image",
            raw_mime=raw_mime or f"image/{raw_fmt.lower()}",
            raw_bytes=len(raw_bytes),
            rendition_profile=profile.name,
            rendition_sha256=rend_sha,
            rendition_mime="image/jpeg",
            rendition_bytes=len(rend_bytes),
            width=rend_w,
            height=rend_h,
            original_width=orig_w,
            original_height=orig_h,
            is_animated=is_animated,
            warnings=warnings,
            est_tokens_by_provider=estimate_tokens_by_provider(rend_w, rend_h),
        )

    def read_rendition_bytes(self, asset_id: str, rendition_profile: str = "max1568_rgb_q85_whitebg") -> bytes:
        self.ensure_rendition(asset_id, rendition_profile)
        return self.rendition_path(asset_id, rendition_profile).read_bytes()

    def get_rendition_info(self, asset_id: str, rendition_profile: str = "max1568_rgb_q85_whitebg") -> dict[str, Any]:
        meta = self.ensure_rendition(asset_id, rendition_profile)
        return meta.model_dump(mode="json")
