"""Unit tests for T4 QLoRA training config, masking, 4-task curriculum, probe, suite, and analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.assets import AssetStore
from core.providers.hf_probe import aggregate_attention_by_spans, classify_prediction
from training.analyze import analyze_experiment, bootstrap_ci, exact_mcnemar_pvalue
from training.config import PINNED_PIXELS, PINNED_TOKENS_PER_IMAGE, preset_for_arm
from training.dataset import (
    TASK_GENERATORS,
    compiled_turns_to_qwen_messages,
    generate_curriculum,
    load_compiled_samples,
)
from training.masking import build_assistant_only_labels, find_visual_token_spans
from training.suite import PRESETS, run_suite


def test_t4_arm_presets_enforce_p0_and_p1_contracts(tmp_path: Path) -> None:
    cfg_a = preset_for_arm(
        "model_a_interleaved_indexed",
        dataset_path=tmp_path / "train.jsonl",
        data_dir=tmp_path / "data",
        output_root=tmp_path / "out",
    )
    cfg_b = preset_for_arm(
        "model_b_batched_indexed",
        dataset_path=tmp_path / "train.jsonl",
        data_dir=tmp_path / "data",
        output_root=tmp_path / "out",
    )
    cfg_c = preset_for_arm(
        "model_c_interleaved_unindexed",
        dataset_path=tmp_path / "train.jsonl",
        data_dir=tmp_path / "data",
        output_root=tmp_path / "out",
    )

    # P0: Model B uses explicit_tags so references are unambiguous at N=2..10
    assert cfg_a.layout == "interleaved" and cfg_a.indexing == "explicit_tags"
    assert cfg_b.layout == "batched_prefix" and cfg_b.indexing == "explicit_tags"
    assert cfg_c.layout == "interleaved" and cfg_c.indexing == "none"

    # P0: Pinned dynamic resolution for 3070/T4 parity
    for cfg in (cfg_a, cfg_b, cfg_c):
        assert cfg.min_pixels == cfg.max_pixels == PINNED_PIXELS
        assert cfg.expected_tokens_per_image == PINNED_TOKENS_PER_IMAGE
        assert cfg.quantize == "4bit"
        assert cfg.dtype == "fp16"
        assert cfg.attn_implementation == "sdpa"
        assert cfg.gradient_checkpointing is True
        assert len(cfg.lora_target_modules) == 7
        assert cfg.freeze_vision_encoder is True
        assert cfg.freeze_merger is True

    assert cfg_a.lora_target_modules == cfg_b.lora_target_modules == cfg_c.lora_target_modules


def test_post_processor_assistant_loss_masking() -> None:
    input_ids = [1, 2, 99, 99, 99, 5, 99, 99, 99, 10, 11, 12, 42, 2, 0]
    labels = build_assistant_only_labels(
        input_ids,
        assistant_header_ids=[10, 11, 12],
        pad_token_id=0,
        image_pad_token_id=99,
    )
    assert labels[:12] == [-100] * 12
    assert labels[12:14] == [42, 2]
    assert labels[14] == -100

    spans = find_visual_token_spans(input_ids, image_pad_token_id=99)
    assert spans == [(2, 5), (6, 9)]

    with pytest.raises(AssertionError, match="image_pad_token_id"):
        build_assistant_only_labels(
            [1, 10, 11, 12, 99, 42],
            assistant_header_ids=[10, 11, 12],
            image_pad_token_id=99,
        )


def test_classify_prediction_and_attribute_swap() -> None:
    assert classify_prediction("4821", "4821", ["1920", "3304"]) == (True, False)
    assert classify_prediction("The code is 1920.", "4821", ["1920", "3304"]) == (False, True)
    assert classify_prediction("9999", "4821", ["1920", "3304"]) == (False, False)


def test_attention_span_aggregation_sharp_vs_uniform() -> None:
    spans = [(1, 3), (4, 6)]
    sharp_attn = [[[0.0, 0.5, 0.5, 0.0, 0.0, 0.0]]]
    res_sharp = aggregate_attention_by_spans(sharp_attn, spans)
    assert res_sharp["mean_mass_per_image"] == [1.0, 0.0]
    assert res_sharp["mean_normalized_entropy"] == 0.0

    uniform_attn = [[[0.0, 0.25, 0.25, 0.0, 0.25, 0.25]]]
    res_unif = aggregate_attention_by_spans(uniform_attn, spans)
    assert res_unif["mean_mass_per_image"] == [0.5, 0.5]
    assert res_unif["mean_normalized_entropy"] == pytest.approx(1.0, abs=1e-4)


def test_four_task_curriculum_and_qwen_message_conversion(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ds_dir = tmp_path / "ds"
    train_p, eval_p = generate_curriculum(
        ds_dir,
        train_samples_per_n=1,
        eval_samples_per_n=1,
        train_counts=[2, 4],
        eval_counts=[4],
        data_dir=data_dir,
    )
    assert train_p.is_file() and eval_p.is_file()

    eval_rows = [json.loads(ln) for ln in eval_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_tasks = {r["task_type"] for r in eval_rows}
    assert seen_tasks == set(TASK_GENERATORS.keys())

    store = AssetStore(data_dir)
    samples = load_compiled_samples(
        eval_p,
        layout="interleaved",
        indexing="explicit_tags",
        rendition_profile="max1568_rgb_q85_whitebg",
    )
    msgs, imgs = compiled_turns_to_qwen_messages(
        samples[0]["compiled_turns"],
        store,
        "max1568_rgb_q85_whitebg",
        assistant_answer=samples[0]["expected_answer"],
    )
    assert len(imgs) == 4
    assert imgs[0].size == (448, 448)
    assert msgs[-1]["role"] == "assistant"


def test_suite_dry_run_and_analyzer_report(tmp_path: Path) -> None:
    for preset_name in PRESETS:
        plan = run_suite(preset_name=preset_name, exp_root=tmp_path / preset_name, dry_run=True)
        assert plan["preset"] == preset_name
        assert len(plan["eval_jobs"]) >= 4

    # Test McNemar exact p-value & report generation
    assert exact_mcnemar_pvalue(10, 0) < 0.01
    assert exact_mcnemar_pvalue(5, 5) == 1.0
    mean_v, lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0])
    assert 0.0 <= lo <= mean_v <= hi <= 1.0

    exp_root = tmp_path / "mock_exp"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True)
    for job, acc_flags in [
        ("model_a_on_interleaved_idx", [True, True, True, True]),
        ("model_b_on_batched_idx", [True, False, False, True]),
    ]:
        rows = [
            {
                "job_name": job,
                "sample_id": f"s{i}",
                "task_type": "attr_swap",
                "n_images": 4 if i < 2 else 8,
                "permutation_seed": None,
                "exact_match": ok,
                "attribute_swap": not ok,
                "mean_layer_entropy": 0.25 if ok else 0.75,
                "layer_profile": [{"layer": 0, "entropy": 0.3, "visual_mass": 0.5}],
            }
            for i, ok in enumerate(acc_flags)
        ]
        (eval_dir / f"{job}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    report = analyze_experiment(exp_root)
    assert report.is_file()
    content = report.read_text(encoding="utf-8")
    assert "Paired Statistical Tests" in content
    assert "model_a_on_interleaved_idx" in content


def test_colab_notebook_structure_and_drive_flush() -> None:
    nb_path = Path("notebooks/colab_train.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    cell3_src = "".join(code_cells[2]["source"])
    assert "drive.flush_and_unmount()" in cell3_src
    assert "runtime.unassign()" in cell3_src
    assert cell3_src.index("drive.flush_and_unmount()") < cell3_src.index("runtime.unassign()")


def test_v2_counterbalanced_twins_recompute_ground_truth(tmp_path: Path) -> None:
    from training.dataset_v2 import V2_BUILDERS, generate_v2_curriculum
    from training.suite_v2 import analyze_v2, run_v2_suite

    tp, ep = generate_v2_curriculum(
        tmp_path / "ds_v2",
        train_per_bucket=1,
        eval_base_per_bucket=2,
        train_counts=[3],
        eval_counts=[3, 5],
        data_dir=tmp_path / "data_v2",
    )
    train_rows = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert {r["task_type"] for r in train_rows} == set(V2_BUILDERS.keys())
    assert len(eval_rows) == 3 * 2 * 2 * 2  # 3 tasks * 2 counts * 2 base * 2 twins (orig+perm)

    # Verify every twin_group_id has both 'orig' and 'perm', and at least some non-commutative twins differ in answer!
    by_group: dict[str, dict[str, dict]] = {}
    for r in eval_rows:
        by_group.setdefault(r["twin_group_id"], {})[r["perm_variant"]] = r
    assert all(set(g.keys()) == {"orig", "perm"} for g in by_group.values())
    assert any(g["orig"]["expected_answer"] != g["perm"]["expected_answer"] for g in by_group.values())

    plan = run_v2_suite(exp_root=tmp_path / "v2_dry", dry_run=True)
    assert plan["eval_samples"] == 240

    # Verify multi-seed pooled analyzer
    mock_root = tmp_path / "v2_mock"
    (mock_root / "evals").mkdir(parents=True)
    for s in (42, 43, 44):
        for prefix, ok_flag in [(f"model_a_s{s}_in", True), (f"model_b_s{s}_in", False)]:
            rows = [
                {
                    "sample_id": f"s_{i}",
                    "task_type": "svhn_arith",
                    "n_images": 9,
                    "exact_match": ok_flag,
                    "attribute_swap": not ok_flag,
                }
                for i in range(6)
            ]
            (mock_root / "evals" / f"{prefix}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
    rep = analyze_v2(mock_root)
    txt = rep.read_text(encoding="utf-8")
    assert "Multi-Seed Mean ± SD Summary" in txt
    assert "Pooled 3-Seed In-Layout" in txt


def test_mechanistic_report_renders_zero_swap_bucket_as_na(tmp_path: Path) -> None:
    from training.mechanistic_report import render_clean_study1_report

    exp_root = tmp_path / "s1_mock"
    eval_dir = exp_root / "evals"
    eval_dir.mkdir(parents=True)
    rows = [
        {
            "job_name": "model_b_on_batched_idx",
            "sample_id": "s0",
            "task_type": "arith_chain",
            "n_images": 4,
            "permutation_seed": None,
            "exact_match": True,
            "attribute_swap": False,
            "mean_layer_entropy": 0.80,
            "layer_profile": [{"layer": 20, "entropy": 0.80, "visual_mass": 0.25}],
        },
        {
            "job_name": "model_b_on_batched_idx",
            "sample_id": "s1",
            "task_type": "arith_chain",
            "n_images": 4,
            "permutation_seed": None,
            "exact_match": False,
            "attribute_swap": False,
            "mean_layer_entropy": 0.85,
            "layer_profile": [{"layer": 20, "entropy": 0.85, "visual_mass": 0.20}],
        },
    ]
    (eval_dir / "model_b_on_batched_idx.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    md_path = render_clean_study1_report(exp_root)
    md_text = md_path.read_text(encoding="utf-8")
    summary = json.loads((exp_root / "mechanistic_summary.json").read_text(encoding="utf-8"))

    assert summary["correct_vs_wrong_midlate_entropy"]["model_b_on_batched_idx"]["swap"] is None
    assert summary["correct_vs_wrong_counts"]["model_b_on_batched_idx"] == {"correct": 1, "wrong": 1, "swap": 0}
    assert "— (n=0)" in md_text
    assert "0.0000" not in md_text


def test_v3_cot_1to1_parity_with_v2_and_strict_cot_extraction(tmp_path: Path) -> None:
    from core.providers.hf_probe import (
        classify_prediction,
        extract_cot_final_integer,
        extract_mcq_choice,
        score_cot_operands,
    )
    from training.dataset_v2 import generate_v2_curriculum
    from training.dataset_v3_cot import generate_v3_cot_curriculum

    # Critical guard: intermediate operands matching expected_answer MUST NOT trigger a false hit!
    bad_trace = "Operands: #1=7, #2=5, #3=3\nStep 1: 7 + 5 = 12\nStep 2: 12 - 3 = 8\nAnswer: 8"
    assert extract_cot_final_integer(bad_trace) == "8"
    assert classify_prediction(bad_trace, "7", ["15"], answer_mode="cot") == (False, False)
    assert classify_prediction(bad_trace, "8", ["15"], answer_mode="cot") == (True, False)
    assert classify_prediction(bad_trace, "9", ["8"], answer_mode="cot") == (False, True)
    assert score_cot_operands(bad_trace, "svhn_arith", ["7", "5", "3"]) == (True, 1.0)
    assert score_cot_operands(bad_trace, "svhn_arith", ["7", "9", "3"]) == (False, pytest.approx(2 / 3, abs=1e-3))

    assert extract_mcq_choice("Let us compare the images. Final Answer: (C)") == "C"
    assert extract_mcq_choice("**Answer**: D") == "D"
    assert extract_mcq_choice("**Answer:** **B**") == "B"
    assert extract_mcq_choice("A dog is sleeping on the wooden floor in the first image") is None
    assert extract_mcq_choice("(A) Two mittens") == "A"
    assert extract_mcq_choice("A") == "A"
    assert classify_prediction("Option B is wrong. Answer: D", "D", ["A", "B", "C"], answer_mode="mcq") == (True, False)
    assert classify_prediction("B. Because it matches.", "D", ["A", "B", "C"], answer_mode="mcq") == (False, True)

    _, ep2 = generate_v2_curriculum(
        tmp_path / "v2",
        train_per_bucket=1,
        eval_base_per_bucket=1,
        train_counts=[3],
        eval_counts=[3, 5],
        seed=100,
        data_dir=tmp_path / "data2",
    )
    _, ep3 = generate_v3_cot_curriculum(
        tmp_path / "v3",
        train_per_bucket=1,
        eval_base_per_bucket=1,
        train_counts=[3],
        eval_counts=[3, 5],
        seed=100,
        data_dir=tmp_path / "data3",
    )
    rows2 = [json.loads(ln) for ln in ep2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows3 = [json.loads(ln) for ln in ep3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows2) == len(rows3)
    for r2, r3 in zip(rows2, rows3):
        assert r2["sample_id"] == r3["sample_id"]
        assert r2["expected_answer"] == r3["expected_answer"]
        a2 = [p["asset_id"] for p in r2["conversation"]["turns"][0]["parts"] if p["type"] == "asset"]
        a3 = [p["asset_id"] for p in r3["conversation"]["turns"][0]["parts"] if p["type"] == "asset"]
        assert a2 == a3
        assert f"Answer: {r3['expected_answer']}" in r3["target_text"]


def test_muirbench_ir_builder_and_exact_topology_classifier() -> None:
    from core.compiler import compile_conversation
    from core.ir import CompileConfig
    from training.dataset_v5_muirbench import build_muir_conversation, classify_muir_topology

    # Inline option images -> inline_interleaved
    conv_inline, topo_inline = build_muir_conversation(
        sample_id="muir_0000",
        question="Identify the map image similar to <image>.",
        options=["None of the choices", "<image>", "<image>", "<image>"],
        asset_ids=["aaaaaaaa11111111", "bbbbbbbb22222222", "cccccccc33333333", "dddddddd44444444"],
    )
    assert topo_inline == "inline_interleaved"
    comp_i = compile_conversation(conv_inline, CompileConfig(layout="interleaved", indexing="explicit_tags"))
    comp_b = compile_conversation(conv_inline, CompileConfig(layout="batched_prefix", indexing="explicit_tags"))
    assert len([p for p in comp_i[0].parts if p.type == "asset"]) == 4
    assert len([p for p in comp_b[0].parts if p.type == "asset"]) == 4

    # Contiguous prefix gallery -> contiguous_gallery
    conv_gal, topo_gal = build_muir_conversation(
        sample_id="muir_0099",
        question="<image> <image> <image> What is the correct order of frames?",
        options=["1-2-3", "3-2-1", "2-1-3"],
        asset_ids=["aaaaaaaa11111111", "bbbbbbbb22222222", "cccccccc33333333"],
    )
    assert topo_gal == "contiguous_gallery"
    assert classify_muir_topology("Question: How many mittens? <image> <image>\nOptions:\n(A) Two\n(A) Four") == "contiguous_gallery"


def test_cross_arch_vlm_probe_preserves_llava_chatml_inline_slots(tmp_path: Path) -> None:
    from PIL import Image
    import io
    from core.compiler import compile_conversation
    from core.ir import AssetPart, CompileConfig, Conversation, TextPart, Turn
    from core.providers.vlm_probe import _detect_arch_family, _prepare_prompt_and_images

    assert _detect_arch_family("Qwen/Qwen2.5-VL-3B-Instruct") == "qwen_vl"
    assert _detect_arch_family("HuggingFaceTB/SmolVLM2-2.2B-Instruct") == "smolvlm"
    assert _detect_arch_family("llava-hf/llava-interleave-qwen-7b-hf") == "llava_chatml"

    store = AssetStore(tmp_path / "data")
    buf1, buf2 = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (64, 64), (200, 10, 10)).save(buf1, format="PNG")
    Image.new("RGB", (64, 64), (10, 10, 200)).save(buf2, format="PNG")
    m1 = store.ingest_image_bytes(buf1.getvalue(), filename="a.png")
    m2 = store.ingest_image_bytes(buf2.getvalue(), filename="b.png")

    conv = Conversation(
        conversation_id="llava_inline_check",
        turns=[
            Turn(
                turn_id="t1",
                role="user",
                parts=[
                    TextPart(text="Alpha "),
                    AssetPart(asset_id=m1.asset_id),
                    TextPart(text=" plus Beta "),
                    AssetPart(asset_id=m2.asset_id),
                    TextPart(text=" equals?"),
                ],
            )
        ],
    )
    compiled_inline = compile_conversation(conv, CompileConfig(layout="interleaved", indexing="explicit_tags"))
    prompt_inline, imgs_inline = _prepare_prompt_and_images(
        compiled_inline, None, "llava_chatml", store, "max1568_rgb_q85_whitebg"
    )
    assert len(imgs_inline) == 2
    # Must NOT hoist <image><image> to prefix — 'plus Beta' must sit strictly between the two <image> tags!
    first_img = prompt_inline.index("<image>")
    second_img = prompt_inline.rindex("<image>")
    mid_span = prompt_inline[first_img + len("<image>") : second_img]
    assert "plus Beta" in mid_span





