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


def test_strict_parsers_reject_sign_decimal_negation_and_truncated_cot() -> None:
    from core.providers.hf_probe import (
        aggregate_attention_by_spans,
        classify_prediction,
        extract_cot_final_integer,
        extract_direct_number,
    )

    # 1. Sign & decimal adversarial guards (Reviewer Critique #6)
    assert classify_prediction("-42", "42", [], answer_mode="direct") == (False, False)
    assert classify_prediction("42", "-42", [], answer_mode="direct") == (False, False)
    assert classify_prediction("2.5", "2", [], answer_mode="direct") == (False, False)
    assert classify_prediction("3 - 6 = -3", "3", ["-3"], answer_mode="direct") == (False, True)
    assert classify_prediction("It is not 42, the answer is 19.", "42", ["19"], answer_mode="direct") == (False, True)
    assert classify_prediction("It is not 42, the answer is 19.", "19", ["42"], answer_mode="direct") == (True, False)
    assert classify_prediction("The answer is not 42.", "42", [], answer_mode="direct") == (False, False)
    assert extract_direct_number("C2-3697", expect_4digit_code=True) == "3697"
    assert classify_prediction("C2-3697", "3697", ["1234"], answer_mode="direct") == (True, False)
    assert classify_prediction("The 4-digit code shown on Item 10 is 10:3719.", "3719", ["1234"], answer_mode="direct") == (True, False)
    assert classify_prediction("There are no cells that differ between Grid 4 and Grid 3.", "4", [], answer_mode="direct") == (False, False)

    # 2. Strict terminal CoT marker guard (no bare last-integer fallback when truncated)
    truncated_cot = "Operands: #1=14, #2=42\nStep 1: 14 + 28 = 42"
    assert extract_cot_final_integer(truncated_cot) is None
    assert classify_prediction(truncated_cot, "42", ["14"], answer_mode="cot") == (False, False)
    assert extract_cot_final_integer(truncated_cot, allow_fallback=True) == "42"
    assert classify_prediction("Step 1: 14 + 28 = 42\nAnswer: 42.5", "42", [], answer_mode="cot") == (False, False)
    assert classify_prediction("Step 1: 14 + 28 = 42\nFinal Answer: -42", "-42", ["42"], answer_mode="cot") == (True, False)
    assert classify_prediction("Therefore, the final answer is `-40`.", "-40", ["40"], answer_mode="cot") == (True, False)
    assert classify_prediction(r"Therefore, the answer is \( 56 \).", "56", ["65"], answer_mode="cot") == (True, False)

    # 3. Target-image grounding metrics in aggregate_attention_by_spans (Reviewer Critique #3)
    # 2 heads, 1 query, seq_len=6, 3 image spans: [0,2), [2,4), [4,6); target_slot = 1
    fake_attn = [
        [[0.05, 0.05, 0.60, 0.20, 0.05, 0.05]],  # head 0 focuses on span 1 (mass 0.80 / 1.00)
        [[0.10, 0.00, 0.50, 0.20, 0.10, 0.10]],  # head 1 focuses on span 1 (mass 0.70 / 1.00)
    ]
    res = aggregate_attention_by_spans(fake_attn, [(0, 2), (2, 4), (4, 6)], target_slot=1)
    assert res["target_image_mass"] == pytest.approx(0.75, abs=1e-5)
    assert res["target_image_share"] == pytest.approx(0.75, abs=1e-5)
    assert res["head_query_top1_target_acc"] == pytest.approx(1.0, abs=1e-5)
    assert res["layer_top1_is_target"] == 1


def test_mrope_posgap_intervention_and_v6_oracle_and_muir_cot_builders(tmp_path: Path) -> None:
    import copy

    from core.compiler import compile_turn
    from core.ir import AssetPart, CompileConfig, CompiledTextPart, TextPart, Turn
    from core.providers.hf_probe import apply_mrope_boundary_posgap, install_qwen_mrope_posgap
    from training.dataset_v3_cot import generate_v3_cot_curriculum
    from training.dataset_v5_muirbench import build_muir_conversation
    from training.suite_v6_revision import (
        build_muirbench_cot_dataset,
        build_oracle_v3_datasets,
        run_v6_revision_suite,
    )

    # 1. Verify batched_suffix places full text & question strictly before gallery with clean newline
    turn = Turn(
        turn_id="t1",
        role="user",
        parts=[
            TextPart(text="Item 1 is "),
            AssetPart(asset_id="aaaaaaaa11111111", fallback_text="item 1"),
            TextPart(text=". Question: What is shown on Item 1?"),
        ],
    )
    cs = compile_turn(turn, CompileConfig(layout="batched_suffix", indexing="explicit_tags"))
    assert isinstance(cs.parts[0], CompiledTextPart)
    assert "Question: What is shown on Item 1?\n[IMG_1]" in cs.parts[0].text
    assert cs.parts[1].type == "asset"

    # 2. Pure-Python tensor mock verifying apply_mrope_boundary_posgap preserves 2D geometry while stretching boundaries
    class _ListTensor:
        def __init__(self, data):
            self.data = copy.deepcopy(data)

        @property
        def shape(self):
            d, s = self.data, []
            while isinstance(d, list):
                s.append(len(d))
                d = d[0] if d else None
            return tuple(s)

        def clone(self):
            return _ListTensor(self.data)

        def tolist(self):
            return copy.deepcopy(self.data)

        def _add_rec(self, node, delta: int):
            if isinstance(node, list):
                return [self._add_rec(x, delta) for x in node]
            return node + delta

        def __add__(self, delta: int):
            return _ListTensor(self._add_rec(self.data, delta))

        def __getitem__(self, idx):
            if isinstance(idx, int):
                res = self.data[idx]
                return _ListTensor(res) if isinstance(res, list) else res
            if isinstance(idx, tuple) and len(idx) == 3:
                _, b_idx, sl = idx
                return _ListTensor([ax[b_idx][sl] for ax in self.data])
            raise TypeError(idx)

        def __setitem__(self, idx, val):
            raw = val.data if isinstance(val, _ListTensor) else val
            if isinstance(idx, int):
                self.data[idx] = copy.deepcopy(raw)
                return
            if isinstance(idx, tuple) and len(idx) == 3:
                _, b_idx, sl = idx
                for ax_i in range(len(self.data)):
                    self.data[ax_i][b_idx][sl] = copy.deepcopy(raw[ax_i])
                return
            raise TypeError(idx)

    inp = _ListTensor([[10, 11, 99, 99, 99, 99, 20, 21, 99, 99, 99, 99, 30, 31]])
    t_axis = [0, 1, 2, 2, 2, 2, 4, 5, 6, 6, 6, 6, 8, 9]
    h_axis = [0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 9]
    w_axis = [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9]
    pos0 = _ListTensor([[t_axis], [h_axis], [w_axis]])  # [3, 1, 14]
    deltas0 = _ListTensor([[-4]])  # 9 + 1 - 14 = -4

    pos_g, deltas_g = apply_mrope_boundary_posgap(pos0, deltas0, inp, image_pad_token_id=99, gap_delta=256)
    for ax in range(3):
        # Within-image 2D spatial diffs (H and W) must remain 100% invariant!
        assert [pos_g.data[ax][0][i + 1] - pos_g.data[ax][0][i] for i in range(2, 5)] == [
            pos0.data[ax][0][i + 1] - pos0.data[ax][0][i] for i in range(2, 5)
        ]
        assert [pos_g.data[ax][0][i + 1] - pos_g.data[ax][0][i] for i in range(8, 11)] == [
            pos0.data[ax][0][i + 1] - pos0.data[ax][0][i] for i in range(8, 11)
        ]
    # Within-clause text diffs must remain +1
    assert pos_g.data[0][0][1] - pos_g.data[0][0][0] == 1
    assert pos_g.data[0][0][7] - pos_g.data[0][0][6] == 1
    assert pos_g.data[0][0][13] - pos_g.data[0][0][12] == 1
    # Cross-boundary jumps increase by +256 at all 4 boundaries (total shift = 1024)
    assert pos_g.data[0][0][2] - pos_g.data[0][0][1] == 1 + 256
    assert pos_g.data[0][0][6] - pos_g.data[1][0][5] == 1 + 256
    assert deltas_g.data[0][0] == -4 + 4 * 256

    # Verify re-entrancy guard prevents double-shifting when outer model delegates to inner model.model
    class _Inner:
        def get_rope_index(self, input_ids):
            return pos0.clone(), deltas0.clone()

    class _Outer:
        def __init__(self):
            self.model = _Inner()

        def get_rope_index(self, input_ids):
            return self.model.get_rope_index(input_ids)

    outer = _Outer()
    with install_qwen_mrope_posgap(outer, image_pad_token_id=99, gap_delta=256) as st:
        _, d_out = outer.get_rope_index(inp)
        assert st["call_count"] == 1
        assert d_out.data[0][0] == -4 + 4 * 256
    _, d_restored = outer.get_rope_index(inp)
    assert d_restored.data[0][0] == -4

    # 3. Verify Oracle-Operand Text-Only Study 3 dataset builder
    data_dir = tmp_path / "v3_data"
    _, v3_eval = generate_v3_cot_curriculum(
        tmp_path / "v3_ds",
        train_per_bucket=1,
        eval_base_per_bucket=1,
        train_counts=[3],
        eval_counts=[3, 5],
        seed=100,
        data_dir=data_dir,
    )
    oracle_files = build_oracle_v3_datasets(
        v3_eval,
        tmp_path / "v3_oracle",
        data_dir=data_dir,
        train_per_bucket=1,
        eval_base_per_bucket=1,
        train_counts=[3],
        eval_counts=[3, 5],
        seed=100,
    )
    assert set(oracle_files.keys()) == {
        "oracle_cot_interleaved_idx",
        "oracle_cot_batched_idx",
        "oracle_direct_interleaved_idx",
        "oracle_direct_batched_idx",
    }
    o_rows = [json.loads(ln) for ln in oracle_files["oracle_cot_batched_idx"].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(o_rows) == 3 * 2 * 1 * 2
    assert all(r["n_images"] == 0 for r in o_rows)
    assert all(all(p["type"] == "text" for p in r["conversation"]["turns"][0]["parts"]) for r in o_rows)
    assert any("[Receipt " in r["conversation"]["turns"][0]["parts"][0]["text"] for r in o_rows)

    # 4. Verify MuirBench CoT dataset builder & v6 dry-run plan
    conv_m, topo_m = build_muir_conversation(
        sample_id="muir_0001",
        question="Compare <image> and <image>.",
        options=["Same", "Different"],
        asset_ids=["aaaaaaaa11111111", "bbbbbbbb22222222"],
    )
    muir_src = tmp_path / "muir_eval.jsonl"
    muir_src.write_text(
        json.dumps(
            {
                "sample_id": "muir_0001",
                "task_type": "Difference Spotting",
                "prompt_topology": topo_m,
                "n_images": 2,
                "conversation": conv_m.model_dump(mode="json"),
                "expected_answer": "B",
                "distractor_answers": ["A"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    muir_cot = build_muirbench_cot_dataset(muir_src, tmp_path / "muir_cot.jsonl")
    cot_row = json.loads(muir_cot.read_text(encoding="utf-8").strip())
    assert "reason step by step" in cot_row["conversation"]["turns"][0]["parts"][0]["text"]
    assert "Do not include any explanation" not in cot_row["conversation"]["turns"][0]["parts"][0]["text"]

    plan = run_v6_revision_suite(exp_root=tmp_path / "v6_dry", dry_run=True)
    assert plan["total_jobs"] == 49


def test_tost_equivalence_subgroup_interaction_and_holm_multiplicity() -> None:
    from training.master_analysis import (
        _cluster_paired_inference,
        _holm_bonferroni,
        _student_t_cdf,
        _subgroup_interaction_test,
    )

    # 1. Verify Student-t CDF against standard critical quantiles (df=30: t=2.042 -> ~0.975)
    assert _student_t_cdf(0.0, 30) == pytest.approx(0.5, abs=1e-7)
    assert _student_t_cdf(2.042272, 30) == pytest.approx(0.975, abs=1e-4)
    assert _student_t_cdf(-2.042272, 30) == pytest.approx(0.025, abs=1e-4)

    # 2. Verify TOST declares equivalence within +/-3 pp for tightly matched clusters, and NOT for noisy wide CIs
    tight_clusters = {f"c{i}": [0.01 if i % 2 == 0 else -0.01] for i in range(80)}
    res_tight = _cluster_paired_inference(tight_clusters, n_perm=1000, n_boot=2000)
    assert res_tight["equiv_3pp"] is True
    assert res_tight["p_tost_3pp"] < 0.001

    noisy_clusters = {f"c{i}": [0.40 if i % 2 == 0 else -0.40] for i in range(20)}
    res_noisy = _cluster_paired_inference(noisy_clusters, n_perm=1000, n_boot=2000)
    assert res_noisy["p_cluster_perm"] == pytest.approx(1.0, abs=0.05)
    assert res_noisy["equiv_3pp"] is False
    assert res_noisy["p_tost_3pp"] > 0.20

    # 3. Verify direct subgroup interaction test (Delta_inline - Delta_gallery) + within-mixed-task control
    rows_i, rows_b = [], []
    for k in range(30):
        # Inline items: Interleaved wins 80% vs 20% (+60 pp)
        rows_i.append({"sample_id": f"inl_{k}", "task_type": "Difference Spotting", "prompt_topology": "inline_interleaved", "exact_match": (k < 24)})
        rows_b.append({"sample_id": f"inl_{k}", "task_type": "Difference Spotting", "prompt_topology": "inline_interleaved", "exact_match": (k < 6)})
        # Gallery items in same mixed task: both 50% (0 pp)
        rows_i.append({"sample_id": f"gal_{k}", "task_type": "Difference Spotting", "prompt_topology": "contiguous_gallery", "exact_match": (k < 15)})
        rows_b.append({"sample_id": f"gal_{k}", "task_type": "contiguous_gallery_unused", "prompt_topology": "contiguous_gallery", "exact_match": (k < 15)})
    inter = _subgroup_interaction_test(
        rows_i,
        rows_b,
        inline_fn=lambda r: r["prompt_topology"] == "inline_interleaved",
        gallery_fn=lambda r: r["prompt_topology"] == "contiguous_gallery",
        n_perm=2000,
        n_boot=1000,
    )
    assert inter["interaction_diff_pp"] == pytest.approx(60.0, abs=1e-2)
    assert inter["p_interaction_perm"] < 0.005
    assert inter["within_mixed_tasks"]["p_within_task_perm"] < 0.005

    # 4. Verify Holm-Bonferroni step-down monotonicity
    holm = _holm_bonferroni([
        {"id": "h1", "raw_p": 0.001},
        {"id": "h2", "raw_p": 0.020},
        {"id": "h3", "raw_p": 0.040},
    ])
    assert [h["p_holm"] for h in holm] == [0.003, 0.04, 0.04]
    assert all(h["reject_fwer_005"] for h in holm)








def test_reviewer_audit_reproduces_study1_and_muirbench_accounting() -> None:
    """Guards the January 2027 audit facts against silent regressions in committed logs or analysis code."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_reviewer_checks", Path("scripts/audit_reviewer_checks.py"))
    audit = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(audit)

    s1 = audit.study1_checks()
    acc = s1["accounting"]["base_interleaved_idx"]
    assert acc["rows"] == 380
    assert acc["rows_by_permutation_seed"] == {"None": 190, "101": 190}
    assert acc["duplicate_rows"] == 0
    keys = s1["answer_keys_identical_across_shuffle"]["base_interleaved_idx"]
    assert keys["identical_expected_answer"] == keys["items_with_both_copies"] == 190

    head = s1["paired_tests_clean_strict"]["base_interleaved_idx vs base_batched_idx"]
    assert (head["acc_a"], head["acc_b"], head["a_only"], head["b_only"]) == (47.9, 37.4, 23, 3)
    assert head["p_exact_mcnemar"] < 1e-4
    legacy = s1["paired_tests_pooled_380_INVALID"]["base_interleaved_idx vs base_batched_idx"]
    assert (legacy["acc_a"], legacy["acc_b"]) == (35.0, 27.1)

    mb = audit.muirbench_checks()
    assert mb["n240_is_subset_of_n720"] is True and mb["overlap"] == 240
    q3 = mb["tagged_inline_topology"]["qwen3b"]
    assert q3["all_720"]["n_pair_clusters"] == 179
    assert q3["added_480_items"]["delta_pp"] > 0


def test_prereg_selector_and_confirmatory_analyzer(tmp_path: Path) -> None:
    from training.suite_v7_prereg import analyze_prereg, select_fresh_inline_pairs

    records = [
        # Pair 1: unseen, inline_interleaved -> KEEP
        {"idx": "10", "counterpart_idx": "11", "task": "T1", "question": "Compare <image> with <image>.", "options": ["A", "B"], "n_images": 2},
        {"idx": "11", "counterpart_idx": "10", "task": "T1", "question": "Compare <image> with <image>.", "options": ["A", "B"], "n_images": 2},
        # Pair 2: one member seen in 720 -> DROP BOTH
        {"idx": "20", "counterpart_idx": "21", "task": "T1", "question": "Compare <image> with <image>.", "options": ["A", "B"], "n_images": 2},
        {"idx": "21", "counterpart_idx": "20", "task": "T1", "question": "Compare <image> with <image>.", "options": ["A", "B"], "n_images": 2},
        # Pair 3: gallery topology -> DROP BOTH
        {"idx": "30", "counterpart_idx": "31", "task": "T2", "question": "<image><image> What is this?", "options": ["A", "B"], "n_images": 2},
        {"idx": "31", "counterpart_idx": "30", "task": "T2", "question": "<image><image> What is this?", "options": ["A", "B"], "n_images": 2},
    ]
    picked, summary = select_fresh_inline_pairs(records, excluded_indices={"20"}, max_images=8)
    assert [records[i]["idx"] for i in picked] == ["10", "11"]
    assert summary["selected_pairs"] == 1

    # Mock confirmatory analysis (H1 strong inline gain on 3B, H2 exact tie on 7B)
    exp = tmp_path / "s6"
    ev = exp / "evals"
    ev.mkdir(parents=True)
    for name, fn in [
        ("s6_qwen3b_interleaved_idx", lambda i: True),
        ("s6_qwen3b_batched_idx", lambda i: i % 3 == 0),
        ("s6_qwen7b_interleaved_idx", lambda i: i % 2 == 0),
        ("s6_qwen7b_batched_idx", lambda i: i % 2 == 0),
    ]:
        rows = [
            {
                "sample_id": f"muir_{i:04d}",
                "muir_idx": str(i),
                "counterpart_idx": str(i + 1 if i % 2 == 0 else i - 1),
                "task_type": "T1",
                "exact_match": fn(i),
            }
            for i in range(40)
        ]
        (ev / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = analyze_prereg(exp)
    assert res["H1_qwen3b"]["supported"] is True
    assert res["H2_qwen7b"]["supported"] is True
    assert (exp / "s6_report.md").is_file()
