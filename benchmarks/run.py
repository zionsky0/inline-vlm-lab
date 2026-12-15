"""Headless 2x2 factorial benchmark runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from collections import defaultdict
from pathlib import Path

from core.assets import AssetStore
from core.capabilities import validate_compiled_request
from core.compiler import compile_conversation
from core.ir import CompileConfig, CompiledAssetPart, Conversation
from core.providers.gemini import GeminiAdapter
from core.store import ExperimentRow, LabStore

FACTORIAL_ARMS = [
    ("interleaved", "none"),
    ("interleaved", "explicit_tags"),
    ("batched_prefix", "none"),
    ("batched_prefix", "explicit_tags"),
]


async def run_sweep(
    dataset_path: Path,
    *,
    model: str = "gemini-4-hydrogen",
    data_dir: Path = Path("data"),
    out_jsonl: Path = Path("runs/bench_results.jsonl"),
    seeds: list[int | None] | None = None,
    rendition_profile: str = "max1568_rgb_q85_whitebg",
    use_files_api: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
) -> None:
    asset_store = AssetStore(data_dir)
    lab_store = LabStore(data_dir / "lab.db")
    adapter = GeminiAdapter(asset_store, lab_store)

    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]

    seed_list = seeds if seeds else [None]
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"ok": 0, "total": 0})
    est_tokens_total = 0

    for item in rows:
        conv = Conversation.model_validate(item["conversation"])
        expected = str(item.get("expected_answer", "")).strip()
        sample_id = item.get("sample_id", conv.conversation_id)

        for layout, indexing in FACTORIAL_ARMS:
            for seed in seed_list:
                cfg = CompileConfig(
                    layout=layout,  # type: ignore[arg-type]
                    indexing=indexing,  # type: ignore[arg-type]
                    rendition_profile=rendition_profile,
                    permutation_seed=seed,
                )
                compiled = compile_conversation(conv, cfg)

                sizes: dict[str, int] = {}
                tokens: dict[str, int] = {}
                mimes: dict[str, str] = {}
                for turn in compiled:
                    for p in turn.parts:
                        if isinstance(p, CompiledAssetPart) and p.asset_id not in sizes:
                            meta = asset_store.ensure_rendition(p.asset_id, rendition_profile)
                            sizes[p.asset_id] = meta.rendition_bytes
                            tokens[p.asset_id] = meta.est_tokens_by_provider.get("gemini", 0)
                            mimes[p.asset_id] = meta.rendition_mime

                val = validate_compiled_request(
                    compiled,
                    sizes,
                    tokens,
                    mimes,
                    provider="gemini",
                    use_files_api=use_files_api,
                )
                if not val.ok:
                    print(f"[SKIP] {sample_id} {layout}/{indexing} seed={seed}: {val.errors}")
                    continue

                est_tokens_total += val.estimated_tokens

                if dry_run:
                    stats[(layout, indexing)]["total"] += 1
                    continue

                resp = await adapter.generate(
                    compiled,
                    model=model,
                    rendition_profile=rendition_profile,
                    use_files_api=use_files_api,
                    temperature=0.0,
                )
                exact = expected.lower() in resp.text.strip().lower() if expected else None
                stats[(layout, indexing)]["total"] += 1
                if exact:
                    stats[(layout, indexing)]["ok"] += 1

                perm_map: dict[str, str] = {}
                for t in compiled:
                    perm_map.update(t.permutation_map)

                exp = ExperimentRow(
                    run_id=uuid.uuid4().hex[:12],
                    sample_id=sample_id,
                    ir_hash=conv.ir_hash(),
                    compile_config=cfg.model_dump(mode="json"),
                    compile_config_hash=cfg.config_hash(),
                    provider="gemini",
                    model=model,
                    prompt_tokens=resp.usage.prompt_tokens,
                    candidates_tokens=resp.usage.candidates_tokens,
                    cached_tokens=resp.usage.cached_tokens,
                    total_tokens=resp.usage.total_tokens,
                    ttft_ms=resp.ttft_ms,
                    total_latency_ms=resp.total_latency_ms,
                    raw_output=resp.text,
                    expected_answer=expected,
                    exact_match=exact,
                    permutation_map=perm_map,
                )
                lab_store.log_experiment(exp, jsonl_path=out_jsonl)

    print("\n=== 2x2 Factorial Summary ===")
    print(f"Estimated total vision tokens: {est_tokens_total}")
    for arm in FACTORIAL_ARMS:
        s = stats[arm]
        if dry_run:
            print(f"  {arm[0]:16s} | {arm[1]:14s} | compiled={s['total']}")
        else:
            acc = (s["ok"] / s["total"] * 100.0) if s["total"] else 0.0
            print(f"  {arm[0]:16s} | {arm[1]:14s} | {s['ok']}/{s['total']} ({acc:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2x2 factorial inline-vs-batched VLM benchmark.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/bench_results.jsonl"))
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-files-api", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        run_sweep(
            args.dataset,
            model=args.model,
            data_dir=args.data_dir,
            out_jsonl=args.out,
            seeds=args.seeds,
            use_files_api=args.use_files_api,
            dry_run=args.dry_run,
            limit=args.limit,
        )
    )


if __name__ == "__main__":
    main()
