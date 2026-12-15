"""Summarize JSONL benchmark results by (layout, indexing) and image count."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(jsonl_path: Path) -> None:
    if not jsonl_path.is_file():
        print(f"No results file found at {jsonl_path}")
        return

    buckets: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"ok": 0, "total": 0, "tokens": 0, "latency_ms": 0.0}
    )

    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cfg = row.get("compile_config", {})
        key = (cfg.get("layout", "?"), cfg.get("indexing", "?"))
        b = buckets[key]
        b["total"] += 1
        if row.get("exact_match") is True:
            b["ok"] += 1
        b["tokens"] += int(row.get("prompt_tokens") or 0)
        b["latency_ms"] += float(row.get("total_latency_ms") or 0.0)

    print(f"\n=== Summary for {jsonl_path} ===")
    print(f"{'Layout':16s} | {'Indexing':14s} | {'Accuracy':14s} | {'Avg Tok':8s} | {'Avg ms':8s}")
    print("-" * 72)
    for (layout, indexing), b in sorted(buckets.items()):
        total = int(b["total"])
        ok = int(b["ok"])
        acc = (ok / total * 100.0) if total else 0.0
        avg_tok = b["tokens"] / total if total else 0
        avg_ms = b["latency_ms"] / total if total else 0
        print(f"{layout:16s} | {indexing:14s} | {ok:2d}/{total:<2d} ({acc:5.1f}%) | {avg_tok:8.0f} | {avg_ms:8.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize inline-vlm-lab JSONL results.")
    parser.add_argument("--input", type=Path, default=Path("runs/bench_results.jsonl"))
    args = parser.parse_args()
    summarize(args.input)


if __name__ == "__main__":
    main()
