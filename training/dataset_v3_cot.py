"""Study 3 (v3_cot) Structured Chain-of-Thought Scratchpad Curriculum Paired 1:1 with Study 2.

Breaks the single-token direct-integer working-memory bottleneck at N >= 5 while preserving:
  1. Bit-for-bit identical RNG trajectory, rendered PNG images, SHA-256 asset IDs, operands,
     operators, and counterbalanced (`orig` + `perm`) ground-truth answers as Study 2 (`seed=100`),
     enabling exact paired sample-by-sample comparison against Study 2 Direct Readout!
  2. Strictly layout-neutral assistant CoT target traces (`target_text`) so `Model A-CoT`
     (`interleaved` + `explicit_tags`) and `Model B-CoT` (`batched_prefix` + `explicit_tags`)
     supervise the exact same assistant tokens and cross-entropy loss denominator.
  3. Explicit per-slot `ground_truth_operands` enabling separate measurement of:
       (a) Visual Operand Binding Accuracy (did the model read every image into the right slot?)
       (b) End-to-End Arithmetic Accuracy (did the final `Answer: <int>` match ground truth?)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from core.assets import AssetStore
from core.ir import AssetPart, Conversation, TextPart, Turn
from training.dataset_v2 import (
    _eval_lr,
    _exec_prog,
    _render_prog_card,
    _render_receipt,
    _render_svhn_plate,
)


def _format_svhn_cot(seq_vals: list[int], ops: list[str]) -> tuple[str, int]:
    op_header = "Operands: " + ", ".join(f"#{i + 1}={v}" for i, v in enumerate(seq_vals))
    lines = [op_header]
    acc = seq_vals[0]
    for step_idx, (op, v) in enumerate(zip(ops, seq_vals[1:]), start=1):
        prev = acc
        if op == "+":
            acc = prev + v
        elif op == "-":
            acc = prev - v
        else:
            acc = prev * v
        lines.append(f"Step {step_idx}: {prev} {op} {v} = {acc}")
    lines.append(f"Answer: {acc}")
    return "\n".join(lines), acc


def _format_receipt_cot(
    seq: list[dict[str, Any]],
    s_a: int,
    f1: str,
    s_b: int,
    f2: str,
    s_c: int,
    f3: str,
) -> tuple[str, int, list[int]]:
    va = int(seq[s_a][f1])
    vb = int(seq[s_b][f2])
    vc = int(seq[s_c][f3])
    s1 = va + vb
    ans = s1 - vc
    lines = [
        f"Fields: R{s_a + 1}.{f1}={va}, R{s_b + 1}.{f2}={vb}, R{s_c + 1}.{f3}={vc}",
        f"Step 1: {va} + {vb} = {s1}",
        f"Step 2: {s1} - {vc} = {ans}",
        f"Answer: {ans}",
    ]
    return "\n".join(lines), ans, [va, vb, vc]


def _format_prog_cot(init_val: int, step_seq: list[tuple[str, int, str]]) -> tuple[str, int, list[str]]:
    lines = [f"Init: {init_val}"]
    gt_ops = [str(init_val)]
    acc = init_val
    sym_map = {"ADD": "+", "SUB": "-", "MUL": "*"}
    for step_idx, (kind, num, _) in enumerate(step_seq, start=1):
        prev = acc
        if kind == "ADD":
            acc = prev + num
        elif kind == "SUB":
            acc = prev - num
        else:
            acc = prev * num
        gt_ops.append(f"{kind}:{num}")
        lines.append(f"Step {step_idx} ({kind} {num}): {prev} {sym_map[kind]} {num} = {acc}")
    lines.append(f"Answer: {acc}")
    return "\n".join(lines), acc, gt_ops


def _build_svhn_cot_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    vals = [rng.randint(2, 19) for _ in range(n)]
    ops = [rng.choice(["+", "-", "*"]) for _ in range(n - 1)]
    if "-" not in ops and "*" not in ops:
        ops[0] = "-"

    assets: list[tuple[str, int]] = []
    for j, v in enumerate(vals):
        png = _render_svhn_plate(rng, v, rng.randint(10, 99), rng.randint(1, 9))
        meta = store.ingest_image_bytes(
            png,
            filename=f"v2_svhn_{split}_n{n}_{idx}_{j}_{v}.png",
            content_type="image/png",
        )
        assets.append((meta.asset_id, v))

    variants: list[tuple[str, list[tuple[str, int]]]] = [("orig", assets)]
    if make_twin:
        perm_assets = list(reversed(assets))
        if [v for _, v in perm_assets] == [v for _, v in assets]:
            perm_assets = assets[1:] + assets[:1]
        variants.append(("perm", perm_assets))

    group_id = f"{split}_svhn_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, seq in variants:
        seq_vals = [v for _, v in seq]
        cot_text, ans = _format_svhn_cot(seq_vals, ops)
        assert ans == _eval_lr(seq_vals, ops)
        rev_ans = _eval_lr(list(reversed(seq_vals)), ops)

        parts: list[Any] = [
            TextPart(
                text=(
                    "Read the large center plaque integer on each street plate (ignore tiny corner unit tags). "
                    "Evaluate strictly left-to-right (no PEMDAS). "
                    "List the operands (#1=..., #2=...), show each arithmetic step, and end with 'Answer: <integer>'.\n"
                )
            )
        ]
        for j, (aid, _) in enumerate(seq):
            if j > 0:
                op_word = {"+": "plus", "-": "minus", "*": "times"}[ops[j - 1]]
                parts.append(TextPart(text=f" {op_word} "))
            parts.append(AssetPart(asset_id=aid, modality="image", fallback_text=f"plate #{j + 1}", label=f"p{j + 1}"))

        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "svhn_arith",
                "prompt_topology": "inline_operator",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "target_text": cot_text,
                "ground_truth_operands": [str(v) for v in seq_vals],
                "distractor_answers": [str(rev_ans)] if rev_ans != ans else [],
            }
        )
    return out


def _build_receipt_cot_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for j in range(n):
        sub = rng.randint(15, 65)
        tax = rng.randint(2, 14)
        tip = rng.randint(3, 18)
        code = f"{chr(65 + (idx + j) % 26)}{rng.randint(10, 99)}"
        png = _render_receipt(rng, code, sub, tax, tip)
        meta = store.ingest_image_bytes(
            png,
            filename=f"v2_rcpt_{split}_n{n}_{idx}_{j}.png",
            content_type="image/png",
        )
        receipts.append({"asset_id": meta.asset_id, "SUB": sub, "TAX": tax, "TIP": tip, "TOT": sub + tax + tip})

    s_a, s_b, s_c = rng.sample(range(n), 3)
    f1, f2, f3 = rng.choice([("TAX", "TIP", "TAX"), ("TIP", "TAX", "SUB"), ("TOT", "SUB", "TIP")])

    variants: list[tuple[str, list[dict[str, Any]]]] = [("orig", receipts)]
    if make_twin:
        shuf = receipts[:]
        shuf.reverse()
        variants.append(("perm", shuf))

    group_id = f"{split}_rcpt_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, seq in variants:
        cot_text, ans, gt_ops = _format_receipt_cot(seq, s_a, f1, s_b, f2, s_c, f3)
        distractors = set()
        for k in range(n):
            if k != s_a:
                d = seq[k][f1] + seq[s_b][f2] - seq[s_c][f3]
                if d != ans:
                    distractors.add(str(d))
            if k != s_c:
                d = seq[s_a][f1] + seq[s_b][f2] - seq[k][f3]
                if d != ans:
                    distractors.add(str(d))

        parts: list[Any] = [
            TextPart(
                text=(
                    "Audit these receipts carefully. Extract the three queried fields (Fields: R<a>.<F>=...), "
                    "show the arithmetic steps, and end with 'Answer: <integer>'.\n"
                )
            )
        ]
        for j, r in enumerate(seq):
            parts.append(TextPart(text=f"Receipt {j + 1}: "))
            parts.append(AssetPart(asset_id=r["asset_id"], modality="image", fallback_text=f"receipt {j + 1}", label=f"r{j + 1}"))
            parts.append(TextPart(text="  "))

        parts.append(
            TextPart(
                text=(
                    f"\nQuestion: Compute ({f1} on Receipt {s_a + 1}) + "
                    f"({f2} on Receipt {s_b + 1}) - ({f3} on Receipt {s_c + 1})."
                )
            )
        )
        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "receipt_audit",
                "prompt_topology": "post_gallery",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "target_text": cot_text,
                "ground_truth_operands": [str(v) for v in gt_ops],
                "distractor_answers": sorted(distractors)[:8],
            }
        )
    return out


def _build_visual_program_cot_records(
    rng: random.Random,
    store: AssetStore,
    split: str,
    n: int,
    idx: int,
    *,
    make_twin: bool,
) -> list[dict[str, Any]]:
    init_val = rng.randint(3, 15)
    start_meta = store.ingest_image_bytes(
        _render_prog_card("START", init_val),
        filename=f"v2_prog_{split}_n{n}_{idx}_start.png",
        content_type="image/png",
    )

    steps: list[tuple[str, int, str]] = []
    kinds = ["ADD", "SUB", "MUL"]
    for j in range(n - 1):
        k = kinds[(idx + j) % 3] if j < 2 else rng.choice(kinds)
        operand = rng.randint(2, 6) if k == "MUL" else rng.randint(2, 14)
        meta = store.ingest_image_bytes(
            _render_prog_card(k, operand),
            filename=f"v2_prog_{split}_n{n}_{idx}_s{j}_{k}_{operand}.png",
            content_type="image/png",
        )
        steps.append((k, operand, meta.asset_id))

    variants: list[tuple[str, list[tuple[str, int, str]]]] = [("orig", steps)]
    if make_twin:
        rev_steps = list(reversed(steps))
        variants.append(("perm", rev_steps))

    group_id = f"{split}_prog_n{n}_{idx:03d}"
    out: list[dict[str, Any]] = []
    for var_name, step_seq in variants:
        cot_text, ans, gt_ops = _format_prog_cot(init_val, step_seq)
        assert ans == _exec_prog(init_val, step_seq)
        rev_ans = _exec_prog(init_val, list(reversed(step_seq)))

        parts: list[Any] = [
            TextPart(
                text=(
                    "Execute this visual program strictly in step order from the initial state. "
                    "Write 'Init: <val>', trace each step 'Step k (<OP> <val>): ...', and end with 'Answer: <integer>'.\n"
                    "Initial state: "
                )
            ),
            AssetPart(asset_id=start_meta.asset_id, modality="image", fallback_text="initial card", label="init"),
            TextPart(text=" "),
        ]
        for j, (_, _, aid) in enumerate(step_seq):
            parts.append(TextPart(text=f"-> Step {j + 1}: "))
            parts.append(AssetPart(asset_id=aid, modality="image", fallback_text=f"step {j + 1} card", label=f"s{j + 1}"))
            parts.append(TextPart(text=" "))

        sid = f"{group_id}_{var_name}"
        conv = Conversation(conversation_id=sid, turns=[Turn(turn_id="t1", role="user", parts=parts)])
        out.append(
            {
                "sample_id": sid,
                "twin_group_id": group_id,
                "perm_variant": var_name,
                "split": split,
                "task_type": "visual_program",
                "prompt_topology": "inline_operator",
                "n_images": n,
                "conversation": conv.model_dump(mode="json"),
                "expected_answer": str(ans),
                "target_text": cot_text,
                "ground_truth_operands": gt_ops,
                "distractor_answers": [str(rev_ans)] if rev_ans != ans else [],
            }
        )
    return out


# Preserve exact V2_BUILDERS iteration order so seed=100 yields bit-for-bit identical images & answers!
V3_COT_BUILDERS = {
    "svhn_arith": _build_svhn_cot_records,
    "receipt_audit": _build_receipt_cot_records,
    "visual_program": _build_visual_program_cot_records,
}


def generate_v3_cot_curriculum(
    out_dir: Path,
    *,
    train_per_bucket: int = 24,
    eval_base_per_bucket: int = 10,
    train_counts: list[int] = [3, 4, 5],
    eval_counts: list[int] = [3, 5, 7, 9],
    seed: int = 100,
    data_dir: Path = Path("data"),
) -> tuple[Path, Path]:
    """Generate Study 3 CoT train split and counterbalanced-twin eval split paired 1:1 with Study 2."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = AssetStore(data_dir)

    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for _tname, builder in V3_COT_BUILDERS.items():
            for n in train_counts:
                for idx in range(train_per_bucket):
                    for rec in builder(rng, store, "train", n, idx, make_twin=False):
                        fh.write(json.dumps(rec) + "\n")

    eval_path = out_dir / "eval.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for _tname, builder in V3_COT_BUILDERS.items():
            for n in eval_counts:
                for idx in range(eval_base_per_bucket):
                    for rec in builder(rng, store, "eval", n, idx, make_twin=True):
                        fh.write(json.dumps(rec) + "\n")

    return train_path, eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Study 3 (v3_cot) CoT scratchpad curriculum.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/v3_cot"))
    parser.add_argument("--train-per-bucket", type=int, default=24)
    parser.add_argument("--eval-base-per-bucket", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    tp, ep = generate_v3_cot_curriculum(
        args.out,
        train_per_bucket=args.train_per_bucket,
        eval_base_per_bucket=args.eval_base_per_bucket,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    t_cnt = sum(1 for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip())
    e_cnt = sum(1 for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"Generated Study 3 CoT dataset: train={t_cnt} ({tp}), eval={e_cnt} ({ep})")


if __name__ == "__main__":
    main()
