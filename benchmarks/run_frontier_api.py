"""Resumable 2x2 factorial Frontier API evaluator (Gemini) matching hf_probe JSONL schema.

Ensures identical IR compilation (`core.compiler.compile_conversation`), rendition bytes,
and strict answer extraction (`classify_prediction` + `score_cot_operands`) between
commercial frontier API models and open-weight Colab T4 models.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import httpx

from core.assets import AssetStore
from core.compiler import compile_conversation
from core.ir import CompileConfig, Conversation
from core.providers.gemini import GeminiAdapter
from core.providers.hf_probe import classify_prediction, score_cot_operands
from core.store import LabStore


async def evaluate_gemini_arm(
    *,
    job_name: str,
    model: str,
    eval_dataset: Path,
    layout: str,
    indexing: str,
    out_jsonl: Path,
    data_dir: Path = Path("data"),
    rendition_profile: str = "max1568_rgb_q85_whitebg",
    answer_mode: str = "cot",
    concurrency: int = 6,
    limit: int | None = None,
) -> dict[str, Any]:
    load_dotenv(Path(".env"), override=True)
    asset_store = AssetStore(data_dir)
    lab_store = LabStore(data_dir / "lab.db")
    adapter = GeminiAdapter(asset_store, lab_store, timeout_seconds=120.0)

    raw_rows = [json.loads(ln) for ln in eval_dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None:
        raw_rows = raw_rows[:limit]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                prev = json.loads(ln)
                completed_ids.add(prev["sample_id"])
                existing_rows.append(prev)
            except Exception:
                continue

    pending = [r for r in raw_rows if r["sample_id"] not in completed_ids]
    print(
        f"[GEMINI EVAL] job={job_name} model={model} layout={layout} indexing={indexing} "
        f"total={len(raw_rows)} done={len(completed_ids)} pending={len(pending)}",
        flush=True,
    )

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    done_new = 0
    ok_new = 0
    limits = httpx.Limits(max_connections=max(20, concurrency * 2), max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(timeout=adapter.timeout, limits=limits) as shared_client:
        async def _eval_one(item: dict[str, Any]) -> dict[str, Any]:
            nonlocal done_new, ok_new
            conv = Conversation.model_validate(item["conversation"])
            cfg = CompileConfig(
                layout=layout,  # type: ignore[arg-type]
                indexing=indexing,  # type: ignore[arg-type]
                rendition_profile=rendition_profile,
            )
            compiled = compile_conversation(conv, cfg)

            async with sem:
                last_err: Exception | None = None
                resp = None
                for attempt in range(12):
                    try:
                        resp = await adapter.generate(
                            compiled,
                            model=model,
                            rendition_profile=rendition_profile,
                            use_files_api=False,
                            temperature=0.0,
                            max_retries=4,
                            client=shared_client,
                        )
                        break
                    except Exception as e:
                        last_err = e
                        wait_s = min(65.0, 4.0 * (1.7 ** attempt))
                        await asyncio.sleep(wait_s)
                if resp is None:
                    raise RuntimeError(f"Gemini generation failed for {item['sample_id']}: {last_err}")

            pred = resp.text.strip()
            expected = str(item["expected_answer"]).strip()
            distractors = [str(x) for x in item.get("distractor_answers", [])]
            exact, is_swap = classify_prediction(pred, expected, distractors, answer_mode=answer_mode)
            task_type = str(item.get("task_type", "unknown"))
            op_exact, op_slot_acc = (
                score_cot_operands(pred, task_type, item.get("ground_truth_operands"))
                if answer_mode == "cot"
                else (None, None)
            )
            row = {
                "job_name": job_name,
                "model": model,
                "sample_id": item["sample_id"],
                "task_type": task_type,
                "prompt_topology": item.get("prompt_topology"),
                "n_images": int(item["n_images"]),
                "layout": layout,
                "indexing": indexing,
                "permutation_seed": None,
                "expected_answer": expected,
                "prediction": pred,
                "answer_mode": answer_mode,
                "exact_match": exact,
                "attribute_swap": is_swap,
                "operand_exact_match": op_exact,
                "operand_slot_acc": op_slot_acc,
                "prompt_tokens": resp.usage.prompt_tokens,
                "candidates_tokens": resp.usage.candidates_tokens,
                "latency_ms": round(resp.total_latency_ms or 0.0, 1),
            }
            async with write_lock:
                with out_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                done_new += 1
                if exact:
                    ok_new += 1
                if done_new % 40 == 0 or done_new == len(pending):
                    print(
                        f"  [{job_name}] +{done_new}/{len(pending)} (total={len(existing_rows) + done_new}/{len(raw_rows)}) "
                        f"new_acc={ok_new / max(1, done_new) * 100:.1f}%",
                        flush=True,
                    )
            return row

        new_rows = await asyncio.gather(*[_eval_one(it) for it in pending])
    all_rows = existing_rows + list(new_rows)

    by_t: dict[str, list[bool]] = defaultdict(list)
    by_n: dict[int, list[bool]] = defaultdict(list)
    for r in all_rows:
        by_t[r["task_type"]].append(bool(r["exact_match"]))
        by_n[int(r["n_images"])].append(bool(r["exact_match"]))

    summary = {
        "job_name": job_name,
        "model": model,
        "layout": layout,
        "indexing": indexing,
        "samples": len(all_rows),
        "overall_acc": round(sum(1 for r in all_rows if r["exact_match"]) / max(1, len(all_rows)), 4),
        "by_task": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_t.items())},
        "by_n": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(by_n.items())},
    }
    print(f"[GEMINI DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemini frontier API across factorial layouts.")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--layout", choices=["interleaved", "batched_prefix"], required=True)
    parser.add_argument("--indexing", choices=["none", "explicit_tags"], default="explicit_tags")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--answer-mode", choices=["direct", "cot", "mcq"], default="cot")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    asyncio.run(
        evaluate_gemini_arm(
            job_name=args.job_name,
            model=args.model,
            eval_dataset=args.eval_dataset,
            layout=args.layout,
            indexing=args.indexing,
            out_jsonl=args.out,
            data_dir=args.data_dir,
            answer_mode=args.answer_mode,
            concurrency=args.concurrency,
            limit=args.limit,
        )
    )


if __name__ == "__main__":
    main()
