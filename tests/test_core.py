"""Unit tests for inline-vlm-lab core package."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from PIL import Image

from core.assets import AssetStore, AssetValidationError
from core.capabilities import validate_compiled_request
from core.compiler import compile_conversation, compile_turn
from core.ir import AssetPart, CompileConfig, CompiledAssetPart, CompiledTextPart, Conversation, TextPart, Turn
from core.providers.gemini import GeminiAdapter
from core.store import ExperimentRow, LabStore, RemoteFileRecord


def _make_png(color=(255, 0, 0), size=(64, 64), mode="RGB") -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_ir_hash_is_deterministic() -> None:
    c1 = Conversation(
        conversation_id="c1",
        turns=[Turn(turn_id="t1", role="user", parts=[TextPart(text="hello")])],
    )
    c2 = Conversation(
        conversation_id="c1",
        turns=[Turn(turn_id="t1", role="user", parts=[TextPart(text="hello")])],
    )
    assert c1.ir_hash() == c2.ir_hash()


def test_compiler_2x2_factorial_layouts() -> None:
    turn = Turn(
        turn_id="t1",
        role="user",
        parts=[
            TextPart(text="Compare "),
            AssetPart(asset_id="aaaaaaaa11111111", fallback_text="this image"),
            TextPart(text=" with "),
            AssetPart(asset_id="bbbbbbbb22222222", fallback_text="that image"),
            TextPart(text="."),
        ],
    )

    # Interleaved, unindexed
    ci = compile_turn(turn, CompileConfig(layout="interleaved", indexing="none"))
    assert [p.type for p in ci.parts] == ["text", "asset", "text", "asset", "text"]

    # Interleaved, indexed
    cii = compile_turn(turn, CompileConfig(layout="interleaved", indexing="explicit_tags"))
    assert isinstance(cii.parts[0], CompiledTextPart)
    assert "[IMG_1]" in cii.parts[0].text
    assert isinstance(cii.parts[1], CompiledAssetPart)
    assert cii.parts[1].tag == "[IMG_1]"

    # Batched prefix, unindexed preserves grammatical fallback_text
    cb = compile_turn(turn, CompileConfig(layout="batched_prefix", indexing="none"))
    assert [p.type for p in cb.parts] == ["asset", "asset", "text"]
    assert isinstance(cb.parts[2], CompiledTextPart)
    assert cb.parts[2].text == "Compare this image with that image."

    # Batched prefix, indexed substitutes tags
    cbi = compile_turn(turn, CompileConfig(layout="batched_prefix", indexing="explicit_tags"))
    assert isinstance(cbi.parts[-1], CompiledTextPart)
    assert "[IMG_1]" in cbi.parts[-1].text and "[IMG_2]" in cbi.parts[-1].text


def test_compiler_permutation_seed_is_deterministic() -> None:
    turn = Turn(
        turn_id="t1",
        role="user",
        parts=[
            AssetPart(asset_id="11111111aaaaaaaa"),
            AssetPart(asset_id="22222222bbbbbbbb"),
            AssetPart(asset_id="33333333cccccccc"),
        ],
    )
    c1 = compile_turn(turn, CompileConfig(permutation_seed=7))
    c2 = compile_turn(turn, CompileConfig(permutation_seed=7))
    assert c1.slot_to_original_index == c2.slot_to_original_index
    assert c1.permutation_map == c2.permutation_map


def test_compiler_reverse_order_and_deictic_fallback() -> None:
    turn = Turn(
        turn_id="t1",
        role="user",
        parts=[
            TextPart(text="whats this "),
            AssetPart(asset_id="aaaaaaaa11111111", fallback_text="this image"),
            TextPart(text=" divided by this "),
            AssetPart(asset_id="bbbbbbbb22222222", fallback_text="this image"),
        ],
    )
    rev = compile_turn(turn, CompileConfig(layout="interleaved", indexing="none", reverse_order=True))
    assert rev.slot_to_original_index == [1, 0]
    assert rev.permutation_map["1"] == "bbbbbbbb22222222"
    assert rev.permutation_map["2"] == "aaaaaaaa11111111"

    batched = compile_turn(turn, CompileConfig(layout="batched_prefix", indexing="none"))
    assert isinstance(batched.parts[-1], CompiledTextPart)
    assert batched.parts[-1].text == "whats this image divided by this image"


def test_compiler_strips_empty_text_parts() -> None:
    turn = Turn(
        turn_id="t1",
        role="user",
        parts=[
            TextPart(text="   "),
            AssetPart(asset_id="aaaaaaaa11111111"),
            TextPart(text=""),
            TextPart(text="hi"),
        ],
    )
    ct = compile_turn(turn, CompileConfig(layout="interleaved", indexing="none"))
    assert [p.type for p in ct.parts] == ["asset", "text"]


def test_asset_store_rejects_svg_and_composites_rgba(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "data")

    with pytest.raises(AssetValidationError, match="SVG"):
        store.ingest_image_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', filename="x.svg")

    rgba_png = _make_png(color=(0, 0, 0, 0), size=(40, 40), mode="RGBA")
    meta = store.ingest_image_bytes(rgba_png, filename="transparent.png", content_type="image/png")
    assert meta.rendition_mime == "image/jpeg"
    assert store.exists(meta.asset_id)

    # Deduplication returns identical asset_id
    meta2 = store.ingest_image_bytes(rgba_png, filename="dup.png", content_type="image/png")
    assert meta2.asset_id == meta.asset_id

    # Verify transparent PNG composited onto white (not black!)
    rend_bytes = store.read_rendition_bytes(meta.asset_id)
    with Image.open(io.BytesIO(rend_bytes)) as out_img:
        assert out_img.getpixel((0, 0)) == (255, 255, 255)


def test_asset_store_warns_on_extreme_aspect_ratio(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "data")
    tall = _make_png(size=(100, 1000))
    meta = store.ingest_image_bytes(tall, filename="tall.png")
    assert any("aspect ratio" in w.lower() for w in meta.warnings)


def test_preflight_validation_and_gemini_wire_order(tmp_path: Path) -> None:
    asset_store = AssetStore(tmp_path / "data")
    lab_store = LabStore(tmp_path / "data" / "lab.db")
    adapter = GeminiAdapter(asset_store, lab_store)

    m1 = asset_store.ingest_image_bytes(_make_png((255, 0, 0)), filename="r.png")
    m2 = asset_store.ingest_image_bytes(_make_png((0, 0, 255)), filename="b.png")

    conv = Conversation(
        conversation_id="conv1",
        turns=[
            Turn(
                turn_id="t1",
                role="user",
                parts=[
                    TextPart(text="First "),
                    AssetPart(asset_id=m1.asset_id),
                    TextPart(text=" then "),
                    AssetPart(asset_id=m2.asset_id),
                ],
            )
        ],
    )
    compiled = compile_conversation(conv, CompileConfig(layout="interleaved", indexing="none"))
    val = validate_compiled_request(
        compiled,
        {m1.asset_id: m1.rendition_bytes, m2.asset_id: m2.rendition_bytes},
        {m1.asset_id: 258, m2.asset_id: 258},
        {m1.asset_id: "image/jpeg", m2.asset_id: "image/jpeg"},
    )
    assert val.ok
    assert val.image_count == 2
    assert val.estimated_tokens == 516

    body = adapter.build_request_body(compiled)
    parts = body["contents"][0]["parts"]
    assert list(parts[0].keys()) == ["text"]
    assert list(parts[1].keys()) == ["inlineData"]
    assert list(parts[2].keys()) == ["text"]
    assert list(parts[3].keys()) == ["inlineData"]


def test_lab_store_ttl_cache_and_logging(tmp_path: Path) -> None:
    store = LabStore(tmp_path / "lab.db")
    now = time.time()
    store.put_remote_file(
        RemoteFileRecord(
            provider="gemini",
            rendition_sha256="abc123",
            remote_uri="https://example.com/file/1",
            mime_type="image/jpeg",
            created_at=now,
            expires_at=now + 3600,
        )
    )
    assert store.get_valid_remote_file("gemini", "abc123") is not None

    # Expired record returns None
    store.put_remote_file(
        RemoteFileRecord(
            provider="gemini",
            rendition_sha256="expired",
            remote_uri="https://example.com/file/2",
            mime_type="image/jpeg",
            created_at=now - 5000,
            expires_at=now + 10,
        )
    )
    assert store.get_valid_remote_file("gemini", "expired") is None

    jsonl = tmp_path / "exp.jsonl"
    store.log_experiment(
        ExperimentRow(
            run_id="r1",
            ir_hash="ih",
            compile_config={"layout": "interleaved"},
            compile_config_hash="ch",
            provider="gemini",
            model="gemini-4-hydrogen",
            raw_output="42",
            exact_match=True,
        ),
        jsonl_path=jsonl,
    )
    assert jsonl.is_file()
    assert len(store.list_recent_runs()) == 1
