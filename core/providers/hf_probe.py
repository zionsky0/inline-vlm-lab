"""Memory-safe eager-mode sliced attention probe and evaluator for Qwen2.5-VL on Colab T4.

Key P0 safeguard:
  Never accumulates [num_layers, B, H, L, L] in VRAM. Each decoder layer's self_attn hook
  slices attention weights strictly to `target_q_indices`, aggregates mass/entropy across
  each image's visual token span, detaches to CPU, and replaces the returned attn_weights
  with `None` so the [1, H, L, L] tensor is freed before the next layer executes.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

from core.assets import AssetStore
from training.config import PINNED_PIXELS
from training.dataset import compiled_turns_to_qwen_messages, load_compiled_samples
from training.masking import find_visual_token_spans


_COT_EXPLICIT_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|final\s+result)\*{0,2}\s*(?:is\b|equals\b|[:=])"
    r"(?!\s*(?:not|n't)\b)(?:[\s\*`\$]|\\\(|\\\[)*([+-]?\d+)(?!\.\d)(?!\d)",
    re.IGNORECASE,
)
_BOXED_INT_RE = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")
_CARD_CODE_RE = re.compile(r"\b(?:C?\d+|ID)\s*[-:]\s*(\d{4})\b", re.IGNORECASE)
_DIRECT_ANS_MARKER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|4-digit\s+code|code|result|count|difference|total|value)"
    r"\*{0,2}\s*(?:shown[^:=\n]{0,25}?\bis\b|is\b|equals\b|[:=])(?!\s*(?:not|n't)\b)"
    r"(?:[\s\*`\$]|\\\(|\\\[)*(?:(?:C?\d+|ID)\s*[-:]\s*)?([+-]?\d+(?:\.\d+)?)(?!\.\d)(?!\d)",
    re.IGNORECASE,
)
_BOXED_NUM_RE = re.compile(r"\\boxed\{\s*([+-]?\d+(?:\.\d+)?)\s*\}")
_TRAIL_EQ_RE = re.compile(r"=\s*\*{0,2}\s*([+-]?\d+(?:\.\d+)?)\s*\*{0,2}\s*\.?\s*$")
_NEGATED_NUM_RE = re.compile(r"\b(?:not|n't|never|!=)\s+([+-]?\d+(?:\.\d+)?)(?!\.\d)(?!\d)", re.IGNORECASE)
_STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.\-+])([+-]?\d+(?:\.\d+)?)(?!\.\d)(?![A-Za-z0-9_])")


def extract_cot_final_integer(prediction: str, *, allow_fallback: bool = False) -> str | None:
    """Extract the final signed integer from a structured or free-form CoT response.

    By default (`allow_fallback=False`), strictly requires an explicit terminal answer marker
    (`Answer: <int>`, `Final Answer = <int>`, `The answer is <int>`, or `\\boxed{<int>}`),
    preventing truncated responses ending in intermediate scratchpad numbers from scoring as answers.
    """
    text = prediction.strip()
    if not text:
        return None

    # 1. Explicit 'Answer: <int>' / 'Final Answer = <int>' / 'The answer is <int>' (take last occurrence)
    explicit = _COT_EXPLICIT_RE.findall(text)
    if explicit:
        return str(int(explicit[-1]))

    # 2. LaTeX \boxed{<int>} (strictly integer, rejecting decimals like \boxed{2.5})
    boxed = _BOXED_INT_RE.findall(text)
    if boxed:
        return str(int(boxed[-1]))

    if not allow_fallback:
        return None

    # Optional legacy fallback (used only in parser sensitivity audits)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for candidate_scope in ([lines[-1]] if lines else []) + [text]:
        eq_matches = re.findall(r"=\s*\*{0,2}\s*([+-]?\d+)(?!\.\d)(?!\d)\s*\*{0,2}\s*\.?\s*$", candidate_scope)
        if eq_matches:
            return str(int(eq_matches[-1]))
        nums = re.findall(r"(?<![A-Za-z0-9_#.\-+])([+-]?\d+)(?!\.\d)(?![A-Za-z0-9_])", candidate_scope)
        if nums:
            return str(int(nums[-1]))
    return None


def extract_direct_number(prediction: str, *, expect_4digit_code: bool = False) -> str | None:
    """Strictly extract a signed numeric answer (or 4-digit card code) from a direct-answer output.

    Prevents sign false-positives (`-42` vs `42`), decimal false-positives (`2.5` vs `2`),
    intermediate-operand matches (`3 - 6 = -3` vs `3`), and negated mentions (`not 42`).
    """
    t = prediction.strip()
    if not t:
        return None

    def _norm(val: str) -> str:
        if re.fullmatch(r"[+-]?\d+", val) and not expect_4digit_code:
            return str(int(val))
        return val.lstrip("+") if expect_4digit_code else val

    t_bare = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", t)
    if t_bare.endswith(".") and not re.search(r"\.\d+$", t_bare):
        t_bare = t_bare[:-1].strip()

    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t_bare):
        return _norm(t_bare)
    if expect_4digit_code:
        m_card = _CARD_CODE_RE.fullmatch(t_bare)
        if m_card:
            return m_card.group(1)

    boxed = _BOXED_NUM_RE.findall(t)
    if boxed:
        return _norm(boxed[-1])

    ans = _DIRECT_ANS_MARKER_RE.findall(t)
    if ans:
        return _norm(ans[-1])

    if expect_4digit_code:
        cards = _CARD_CODE_RE.findall(t)
        if len(set(cards)) == 1:
            return cards[0]

    eq = _TRAIL_EQ_RE.findall(t)
    if eq:
        return _norm(eq[-1])

    negated = set(_NEGATED_NUM_RE.findall(t))
    nums = [n for n in _STANDALONE_NUM_RE.findall(t) if n not in negated]
    if len(nums) == 1:
        return _norm(nums[0])
    return None


def extract_mcq_choice(prediction: str) -> str | None:
    """Extract multiple-choice option letter (A-H) or binary Yes/No from direct or CoT output."""
    text = prediction.strip()
    if not text:
        return None

    explicit = re.findall(
        r"(?:final\s+answer|the\s+answer|answer|correct\s+option|correct\s+choice|best\s+option|best\s+choice|option|choice)"
        r"\*{0,2}\s*(?:is\b|would\s+be\b|[:=])\*{0,2}\s*\*{0,2}\s*\(?([A-H]|Yes|No)\)?(?![A-Za-z])",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        tok = explicit[-1]
        return tok.capitalize() if tok.lower() in ("yes", "no") else tok.upper()

    boxed = re.findall(r"\\boxed\{\s*\(?([A-H]|Yes|No)\)?\s*\}", text, flags=re.IGNORECASE)
    if boxed:
        tok = boxed[-1]
        return tok.capitalize() if tok.lower() in ("yes", "no") else tok.upper()

    # Binary Yes/No at start
    lead_yn = re.match(r"^\s*\*{0,2}(Yes|No)\*{0,2}(?:[\.\)\s:,]|$)", text, flags=re.IGNORECASE)
    if lead_yn:
        return lead_yn.group(1).capitalize()

    # Leading option letter: require uppercase [A-H] AND either parentheses '(A)', punctuation 'A.'/'A)'/'A:', or end-of-string
    # so English sentences starting with the article 'A dog...' never falsely match option 'A'!
    lead_opt = re.match(r"^\s*\*{0,2}(?:\(([A-H])\)\*{0,2}|([A-H])\*{0,2}\s*(?:[\.\):]|$))", text)
    if lead_opt:
        tok = lead_opt.group(1) or lead_opt.group(2)
        return tok.upper()

    tail = re.findall(r"\(([A-H])\)\s*(?:is\s+(?:the\s+)?correct(?:\s+answer)?|is\s+right|\.?)\s*$", text, flags=re.IGNORECASE)
    if tail:
        return tail[-1].upper()
    return None


def score_cot_operands(
    prediction: str,
    task_type: str,
    ground_truth_operands: Sequence[Any] | None,
) -> tuple[bool | None, float | None]:
    """Compare extracted visual operands in CoT trace against ground-truth slot operands."""
    if not ground_truth_operands:
        return None, None
    gt = [str(x).strip() for x in ground_truth_operands]
    extracted: list[str] = []

    if task_type == "svhn_arith":
        extracted = [
            str(int(x))
            for x in re.findall(r"#\d+\*{0,2}\s*[:=]\s*\*{0,2}([+-]?\d+)", prediction)
        ]
    elif task_type == "receipt_audit":
        extracted = [
            str(int(x))
            for x in re.findall(r"R\d+\.[A-Z]+\*{0,2}\s*[:=]\s*\*{0,2}([+-]?\d+)", prediction, flags=re.IGNORECASE)
        ]
    elif task_type == "visual_program":
        init_m = re.search(r"Init\*{0,2}\s*[:=]\s*\*{0,2}([+-]?\d+)", prediction, flags=re.IGNORECASE)
        steps_m = re.findall(
            r"\(\s*\*{0,2}(ADD|SUB|MUL)\*{0,2}\s+[x+\-]?\s*([+-]?\d+)\s*\)",
            prediction,
            flags=re.IGNORECASE,
        )
        if init_m:
            extracted.append(str(int(init_m.group(1))))
        for op_name, val_s in steps_m:
            extracted.append(f"{op_name.upper()}:{int(val_s)}")

    if not extracted:
        return False, 0.0

    matches = sum(1 for i, g in enumerate(gt) if i < len(extracted) and extracted[i] == g)
    slot_acc = round(matches / len(gt), 4)
    exact_all = (len(extracted) == len(gt)) and (extracted == gt)
    return exact_all, slot_acc


def classify_prediction(
    prediction: str,
    expected_answer: str,
    distractor_answers: Sequence[str],
    *,
    answer_mode: str = "direct",
    allow_cot_fallback: bool = False,
) -> tuple[bool, bool]:
    """Return `(exact_match, is_attribute_swap)` according to `answer_mode`."""
    pred_clean = prediction.strip()
    exp_clean = expected_answer.strip()
    if not exp_clean:
        return False, False

    if answer_mode == "cot":
        extracted = extract_cot_final_integer(pred_clean, allow_fallback=allow_cot_fallback)
        if extracted is None:
            return False, False
        try:
            exp_norm = str(int(exp_clean))
        except ValueError:
            exp_norm = exp_clean
        if extracted == exp_norm:
            return True, False
        dist_norm = set()
        for d in distractor_answers:
            dc = str(d).strip()
            if dc:
                try:
                    dist_norm.add(str(int(dc)))
                except ValueError:
                    dist_norm.add(dc)
        dist_norm.discard(exp_norm)
        return False, (extracted in dist_norm)

    if answer_mode == "mcq":
        choice = extract_mcq_choice(pred_clean)
        if choice is None:
            return False, False
        if choice.lower() == exp_clean.lower():
            return True, False
        for d in distractor_answers:
            dc = str(d).strip()
            if dc and dc.lower() != exp_clean.lower() and choice.lower() == dc.lower():
                return False, True
        return False, False

    # Direct answer mode: use strict numeric/code extraction when expected_answer is an integer/float
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", exp_clean):
        is_code = bool(len(exp_clean) == 4 and exp_clean.isdigit())
        extracted_num = extract_direct_number(pred_clean, expect_4digit_code=is_code)
        if extracted_num is None:
            return False, False
        exp_norm = exp_clean if is_code else (
            str(int(exp_clean)) if re.fullmatch(r"[+-]?\d+", exp_clean) else exp_clean
        )
        if extracted_num == exp_norm:
            return True, False
        dist_norm = set()
        for d in distractor_answers:
            dc = str(d).strip()
            if dc:
                d_val = dc if is_code else (str(int(dc)) if re.fullmatch(r"[+-]?\d+", dc) else dc)
                if d_val != exp_norm:
                    dist_norm.add(d_val)
        return False, (extracted_num in dist_norm)

    exact = bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(exp_clean)}(?![A-Za-z0-9_])", pred_clean, re.IGNORECASE))
    if exact:
        return True, False

    for d in distractor_answers:
        dc = str(d).strip()
        if dc and dc.lower() != exp_clean.lower():
            if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(dc)}(?![A-Za-z0-9_])", pred_clean, re.IGNORECASE):
                return False, True
    return False, False


def aggregate_attention_by_spans(
    attn_slice: Any,
    visual_spans: Sequence[tuple[int, int]],
    target_slot: int | None = None,
) -> dict[str, Any]:
    """Aggregate `[H, Q, L]` attention weights over image token spans."""
    num_images = len(visual_spans)
    if hasattr(attn_slice, "detach"):
        num_heads = int(attn_slice.shape[0])
        if num_heads > 0 and num_images > 0:
            import torch

            f_slice = attn_slice.detach().float()
            span_sums = torch.stack([f_slice[:, :, s:e].sum(dim=-1) for (s, e) in visual_spans], dim=-1)
            masses_data: list[list[list[float]]] = span_sums.cpu().tolist()
        else:
            masses_data = []
    else:
        num_heads = len(attn_slice)
        if num_heads > 0 and num_images > 0:
            masses_data = [
                [[float(sum(q_row[s:e])) for (s, e) in visual_spans] for q_row in head_queries]
                for head_queries in attn_slice
            ]
        else:
            masses_data = []

    has_valid_target = target_slot is not None and 0 <= int(target_slot) < num_images
    if num_heads == 0 or num_images == 0:
        return {
            "num_heads": num_heads,
            "num_images": num_images,
            "mean_mass_per_image": [],
            "mean_total_visual_mass": 0.0,
            "mean_normalized_entropy": 0.0,
            "per_head_entropy": [],
            "target_image_mass": None,
            "target_image_share": None,
            "head_query_top1_target_acc": None,
            "layer_top1_is_target": None,
        }

    accum_image_mass = [0.0] * num_images
    total_visual_mass_sum = 0.0
    per_head_entropy: list[float] = []
    log_n = math.log(num_images) if num_images > 1 else 1.0
    total_hq = 0
    active_hq = 0
    target_share_sum = 0.0
    target_top1_hits = 0
    t_idx = int(target_slot) if has_valid_target else -1

    for h in range(num_heads):
        head_queries = masses_data[h]
        head_ent_sum = 0.0
        num_q = len(head_queries)
        for masses in head_queries:
            tot = sum(masses)
            total_visual_mass_sum += tot
            total_hq += 1
            for k, m in enumerate(masses):
                accum_image_mass[k] += m

            if tot > 1e-12:
                active_hq += 1
                if has_valid_target:
                    target_share_sum += masses[t_idx] / tot
                    best_k = max(range(num_images), key=lambda idx: masses[idx])
                    if best_k == t_idx:
                        target_top1_hits += 1
                if num_images > 1:
                    ent = 0.0
                    for m in masses:
                        p = m / tot
                        if p > 1e-12:
                            ent -= p * math.log(p)
                    head_ent_sum += ent / log_n
        per_head_entropy.append(round(head_ent_sum / max(1, num_q), 5))

    denom = max(1, total_hq)
    mean_masses = [round(m / denom, 6) for m in accum_image_mass]
    layer_top1 = None
    if has_valid_target and sum(mean_masses) > 1e-12:
        layer_top1 = int(max(range(num_images), key=lambda idx: mean_masses[idx]) == t_idx)

    return {
        "num_heads": num_heads,
        "num_images": num_images,
        "mean_mass_per_image": mean_masses,
        "mean_total_visual_mass": round(total_visual_mass_sum / denom, 6),
        "mean_normalized_entropy": round(sum(per_head_entropy) / max(1, len(per_head_entropy)), 5),
        "per_head_entropy": per_head_entropy,
        "target_image_mass": round(accum_image_mass[t_idx] / denom, 6) if has_valid_target else None,
        "target_image_share": round(target_share_sum / max(1, active_hq), 6) if has_valid_target else None,
        "head_query_top1_target_acc": round(target_top1_hits / max(1, active_hq), 6) if has_valid_target else None,
        "layer_top1_is_target": layer_top1,
    }


def apply_mrope_boundary_posgap(
    position_ids: Any,
    mrope_deltas: Any,
    input_ids: Any,
    image_pad_token_id: int,
    gap_delta: int,
) -> tuple[Any, Any]:
    """Inject `+gap_delta` rotary position spacing at every text<->image boundary.

    Holds `input_ids`, causal attention mask, internal 2D `(T, H, W)` image patch geometry,
    and within-clause text spacing strictly invariant while stretching cross-modal rotary distance.
    """
    if gap_delta == 0 or input_ids is None:
        return position_ids, mrope_deltas

    pos = position_ids.clone()
    deltas = mrope_deltas.clone() if mrope_deltas is not None else None
    batch_size = int(input_ids.shape[0])

    for b in range(batch_size):
        ids_list = input_ids[b].tolist()
        spans = find_visual_token_spans(ids_list, image_pad_token_id)
        if not spans:
            continue
        total_shift = 0
        seq_len = len(ids_list)
        for s_k, e_k in spans:
            if s_k > 0:
                pos[:, b, s_k:] = pos[:, b, s_k:] + gap_delta
                total_shift += gap_delta
            if e_k < seq_len:
                pos[:, b, e_k:] = pos[:, b, e_k:] + gap_delta
                total_shift += gap_delta
        if deltas is not None and total_shift != 0:
            deltas[b] = deltas[b] + total_shift

    return pos, deltas


@contextmanager
def install_qwen_mrope_posgap(
    model: Any,
    *,
    image_pad_token_id: int,
    gap_delta: int,
) -> Iterator[dict[str, int]]:
    """Temporarily wrap `get_rope_index` on Qwen2.5-VL to inject boundary position-ID gaps."""
    state = {"call_count": 0}
    if gap_delta == 0:
        yield state
        return

    targets: list[tuple[Any, Any]] = []
    seen_ids: set[int] = set()
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None),
    ]
    for obj in candidates:
        if obj is not None and id(obj) not in seen_ids and hasattr(obj, "get_rope_index"):
            seen_ids.add(id(obj))
            targets.append((obj, obj.get_rope_index))

    if not targets:
        raise RuntimeError("Could not locate get_rope_index on Qwen2.5-VL model for position-gap intervention.")

    in_wrapper = False

    def _make_wrapped(orig_fn: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            nonlocal in_wrapper
            if in_wrapper:
                return orig_fn(*args, **kwargs)
            in_wrapper = True
            try:
                pos_ids, mrope_deltas = orig_fn(*args, **kwargs)
                inp_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
                if inp_ids is not None:
                    pos_ids, mrope_deltas = apply_mrope_boundary_posgap(
                        pos_ids, mrope_deltas, inp_ids, image_pad_token_id, gap_delta
                    )
                    state["call_count"] += 1
                return pos_ids, mrope_deltas
            finally:
                in_wrapper = False

        return _wrapped

    for obj, orig_fn in targets:
        setattr(obj, "get_rope_index", _make_wrapped(orig_fn))
    try:
        yield state
    finally:
        for obj, orig_fn in targets:
            setattr(obj, "get_rope_index", orig_fn)


def _find_decoder_layers(model: Any) -> list[Any]:
    candidates = [
        lambda m: m.base_model.model.model.layers,
        lambda m: m.model.layers,
        lambda m: m.model.language_model.layers,
        lambda m: m.base_model.model.model.language_model.layers,
    ]
    for getter in candidates:
        try:
            layers = getter(model)
            if layers is not None and len(layers) > 0:
                return list(layers)
        except AttributeError:
            continue
    raise RuntimeError("Could not locate decoder layers for attention hooks.")


def evaluate_and_probe(
    *,
    model_id: str,
    eval_dataset: Path,
    layout: str,
    indexing: str,
    out_jsonl: Path,
    adapter_dir: Path | None = None,
    job_name: str = "eval",
    data_dir: Path = Path("data"),
    rendition_profile: str = "max1568_rgb_q85_whitebg",
    min_pixels: int = PINNED_PIXELS,
    max_pixels: int = PINNED_PIXELS,
    quantize: str = "4bit",
    max_new_tokens: int = 16,
    answer_mode: str = "direct",
    eval_seeds: Sequence[int | None] = (None,),
    probe_attention: bool = True,
    position_gap: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run greedy generation + memory-safe eager attention probing on Colab T4."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    compute_dtype = torch.float16
    bnb_config = None
    if quantize == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    image_pad_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    # P0: Load strictly in eager mode when probing attention so weights materialize
    attn_impl = "eager" if probe_attention else "sdpa"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    layers = _find_decoder_layers(model) if probe_attention else []
    asset_store = AssetStore(data_dir)
    device = next(model.parameters()).device
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Resume support within a single eval file: skip already written (sample_id, seed)
    completed_keys: set[tuple[str, Any]] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                prev = json.loads(ln)
                completed_keys.add((prev["sample_id"], prev.get("permutation_seed")))
            except Exception:
                continue

    by_n: dict[int, dict[str, int]] = {}
    by_task: dict[str, dict[str, int]] = {}

    is_7b = "7b" in model_id.lower()

    for seed in eval_seeds:
        samples = load_compiled_samples(
            eval_dataset,
            layout=layout,
            indexing=indexing,
            rendition_profile=rendition_profile,
            permutation_seed=seed,
            limit=limit,
        )
        pending_samples = [s for s in samples if (s["sample_id"], seed) not in completed_keys]

        if not probe_attention and position_gap == 0 and len(pending_samples) > 1:
            # Fast T4-safe batched left-padded greedy SDPA decoding grouped by n_images
            by_img_count: dict[int, list[dict[str, Any]]] = {}
            for s in pending_samples:
                by_img_count.setdefault(int(s["n_images"]), []).append(s)

            for n_im_key in sorted(by_img_count.keys()):
                grp = by_img_count[n_im_key]
                bsz = (4 if n_im_key <= 5 else 2) if is_7b else (8 if n_im_key <= 5 else 4)
                for start_i in range(0, len(grp), bsz):
                    chunk = grp[start_i : start_i + bsz]
                    b_prompts: list[str] = []
                    b_images: list[Any] = []
                    for sample in chunk:
                        msgs, imgs = compiled_turns_to_qwen_messages(
                            sample["compiled_turns"],
                            asset_store,
                            rendition_profile,
                            assistant_answer=None,
                        )
                        b_prompts.append(
                            processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        )
                        b_images.extend(imgs)

                    inputs = processor(
                        text=b_prompts,
                        images=b_images if b_images else None,
                        padding=True,
                        return_tensors="pt",
                    )
                    padded_len = int(inputs["input_ids"].shape[1])
                    inputs_dev = {k: v.to(device) for k, v in inputs.items()}
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **inputs_dev,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                        )
                    per_item_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(chunk)), 2)

                    for b_idx, sample in enumerate(chunk):
                        pred = tokenizer.decode(gen_ids[b_idx, padded_len:], skip_special_tokens=True).strip()
                        bpe_gen_tokens = len(tokenizer.encode(pred, add_special_tokens=False)) if pred else 0
                        expected = sample["expected_answer"]
                        exact, is_swap = classify_prediction(
                            pred,
                            expected,
                            sample.get("distractor_answers", []),
                            answer_mode=answer_mode,
                        )
                        n_img = int(sample["n_images"])
                        task_type = str(sample.get("task_type", "unknown"))
                        op_exact, op_slot_acc = (
                            score_cot_operands(pred, task_type, sample.get("ground_truth_operands"))
                            if answer_mode == "cot"
                            else (None, None)
                        )
                        for bucket_map, key in ((by_n, n_img), (by_task, task_type)):
                            bucket_map.setdefault(key, {"ok": 0, "swap": 0, "total": 0})
                            bucket_map[key]["total"] += 1
                            if exact:
                                bucket_map[key]["ok"] += 1
                            if is_swap:
                                bucket_map[key]["swap"] += 1

                        row = {
                            "job_name": job_name,
                            "sample_id": sample["sample_id"],
                            "task_type": task_type,
                            "n_images": n_img,
                            "layout": layout,
                            "indexing": indexing,
                            "permutation_seed": seed,
                            "adapter_dir": str(adapter_dir) if adapter_dir else None,
                            "expected_answer": expected,
                            "prediction": pred,
                            "answer_mode": answer_mode,
                            "exact_match": exact,
                            "attribute_swap": is_swap,
                            "operand_exact_match": op_exact,
                            "operand_slot_acc": op_slot_acc,
                            "prompt_topology": sample.get("prompt_topology"),
                            "target_slot": sample.get("target_slot"),
                            "position_gap": position_gap,
                            "max_new_tokens": max_new_tokens,
                            "gen_tokens": bpe_gen_tokens,
                            "latency_ms": per_item_ms,
                            "seq_len": padded_len,
                            "mean_layer_entropy": None,
                            "layer_profile": [],
                        }
                        with out_jsonl.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row) + "\n")
                            fh.flush()
                            os.fsync(fh.fileno())

                    done_so_far = sum(v["total"] for v in by_task.values())
                    ok_so_far = sum(v["ok"] for v in by_task.values())
                    print(
                        f"  [{job_name}] {done_so_far}/{len(pending_samples)} running_acc={ok_so_far / max(1, done_so_far) * 100:.1f}%",
                        flush=True,
                    )
                    del inputs_dev, gen_ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            continue

        verified_posgap = False
        with install_qwen_mrope_posgap(
            model,
            image_pad_token_id=image_pad_token_id,
            gap_delta=position_gap,
        ) as posgap_state:
            for sample in pending_samples:
                for obj in (model, getattr(model, "model", None)):
                    if obj is not None and hasattr(obj, "rope_deltas"):
                        obj.rope_deltas = None
                messages, images = compiled_turns_to_qwen_messages(
                    sample["compiled_turns"],
                    asset_store,
                    rendition_profile,
                    assistant_answer=None,
                )
                prompt_str = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=[prompt_str],
                    images=images if images else None,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids_list = inputs["input_ids"][0].tolist()
                visual_spans = find_visual_token_spans(input_ids_list, image_pad_token_id)
                target_slot = sample.get("target_slot")

                seq_len = len(input_ids_list)
                target_q_indices = list(range(max(0, seq_len - 4), seq_len))
                inputs_dev = {k: v.to(device) for k, v in inputs.items()}

                layer_summaries: list[dict[str, Any]] = []
                if probe_attention:
                    handles = []

                    def _make_hook(layer_idx: int):
                        def _hook(_module, _args, output):
                            if not isinstance(output, tuple) or len(output) < 2:
                                raise RuntimeError(
                                    f"Layer {layer_idx} self_attn did not return (attn_out, attn_weights)."
                                )
                            attn_out, attn_weights = output[0], output[1]
                            if layer_idx == 0 and attn_weights is None:
                                raise RuntimeError(
                                    "Layer 0 attn_weights is None! Ensure attn_implementation='eager' and output_attentions=True."
                                )
                            if attn_weights is not None:
                                sliced = attn_weights[0, :, target_q_indices, :]
                                summary = aggregate_attention_by_spans(
                                    sliced, visual_spans, target_slot=target_slot
                                )
                                summary["layer"] = layer_idx
                                layer_summaries.append(summary)
                            return (attn_out, None) + output[2:]

                        return _hook

                    for li, layer in enumerate(layers):
                        handles.append(layer.self_attn.register_forward_hook(_make_hook(li)))

                    try:
                        with torch.no_grad():
                            try:
                                model(**inputs_dev, output_attentions=True, use_cache=False, logits_to_keep=1)
                            except TypeError:
                                model(**inputs_dev, output_attentions=True, use_cache=False)
                    finally:
                        for h in handles:
                            h.remove()

                for obj in (model, getattr(model, "model", None)):
                    if obj is not None and hasattr(obj, "rope_deltas"):
                        obj.rope_deltas = None
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_ids = model.generate(
                        **inputs_dev,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if position_gap != 0 and not verified_posgap:
                    assert posgap_state["call_count"] > 0, (
                        f"MRoPE position_gap={position_gap} requested, but get_rope_index wrapper was never invoked!"
                    )
                    print(
                        f"[POSGAP GUARD OK] {job_name} gap_delta={position_gap} calls={posgap_state['call_count']}",
                        flush=True,
                    )
                    verified_posgap = True

                gen_tail = gen_ids[0, seq_len:]
                pred = tokenizer.decode(gen_tail, skip_special_tokens=True).strip()
                bpe_gen_tokens = len(tokenizer.encode(pred, add_special_tokens=False)) if pred else 0
                expected = sample["expected_answer"]
                exact, is_swap = classify_prediction(
                    pred,
                    expected,
                    sample.get("distractor_answers", []),
                    answer_mode=answer_mode,
                )
                n_img = int(sample["n_images"])
                task_type = str(sample.get("task_type", "unknown"))
                op_exact, op_slot_acc = (
                    score_cot_operands(pred, task_type, sample.get("ground_truth_operands"))
                    if answer_mode == "cot"
                    else (None, None)
                )

                for bucket_map, key in ((by_n, n_img), (by_task, task_type)):
                    bucket_map.setdefault(key, {"ok": 0, "swap": 0, "total": 0})
                    bucket_map[key]["total"] += 1
                    if exact:
                        bucket_map[key]["ok"] += 1
                    if is_swap:
                        bucket_map[key]["swap"] += 1

                done_so_far = sum(v["total"] for v in by_task.values())
                ok_so_far = sum(v["ok"] for v in by_task.values())
                if done_so_far % 20 == 0:
                    print(
                        f"  [{job_name}] {done_so_far}/{len(samples)} running_acc={ok_so_far / max(1, done_so_far) * 100:.1f}%",
                        flush=True,
                    )

                mean_ent = (
                    sum(ls["mean_normalized_entropy"] for ls in layer_summaries) / max(1, len(layer_summaries))
                    if layer_summaries
                    else None
                )
                compact_layers = [
                    {
                        "layer": ls["layer"],
                        "entropy": ls["mean_normalized_entropy"],
                        "visual_mass": ls["mean_total_visual_mass"],
                        "image_masses": ls["mean_mass_per_image"],
                        "target_image_mass": ls["target_image_mass"],
                        "target_image_share": ls["target_image_share"],
                        "head_query_top1_target_acc": ls["head_query_top1_target_acc"],
                        "layer_top1_is_target": ls["layer_top1_is_target"],
                    }
                    for ls in layer_summaries
                ]

                row = {
                    "job_name": job_name,
                    "sample_id": sample["sample_id"],
                    "task_type": task_type,
                    "n_images": n_img,
                    "layout": layout,
                    "indexing": indexing,
                    "permutation_seed": seed,
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "expected_answer": expected,
                    "prediction": pred,
                    "answer_mode": answer_mode,
                    "exact_match": exact,
                    "attribute_swap": is_swap,
                    "operand_exact_match": op_exact,
                    "operand_slot_acc": op_slot_acc,
                    "prompt_topology": sample.get("prompt_topology"),
                    "target_slot": target_slot,
                    "position_gap": position_gap,
                    "max_new_tokens": max_new_tokens,
                    "gen_tokens": bpe_gen_tokens,
                    "latency_ms": latency_ms,
                    "seq_len": seq_len,
                    "mean_layer_entropy": round(mean_ent, 5) if mean_ent is not None else None,
                    "layer_profile": compact_layers,
                }
                with out_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

                del inputs_dev, gen_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    summary = {
        "job_name": job_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else "base",
        "layout": layout,
        "indexing": indexing,
        "accuracy_by_n": {
            str(k): {
                "ok": v["ok"],
                "swap": v["swap"],
                "total": v["total"],
                "acc": round(v["ok"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(by_n.items())
        },
        "accuracy_by_task": {
            k: {
                "ok": v["ok"],
                "swap": v["swap"],
                "total": v["total"],
                "acc": round(v["ok"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(by_task.items())
        },
    }
    print(f"[EVAL DONE] {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-safe eager attention probe & evaluator.")
    parser.add_argument("--job-name", default="eval")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--layout", choices=["interleaved", "batched_prefix", "batched_suffix"], required=True)
    parser.add_argument("--indexing", choices=["none", "explicit_tags"], default="explicit_tags")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-seeds", type=str, nargs="*", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--answer-mode", choices=["direct", "cot", "mcq"], default="direct")
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--position-gap", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.eval_seeds:
        seeds: list[int | None] = [
            None if s.lower() == "none" else int(s) for s in args.eval_seeds
        ]
    else:
        seeds = [None]
    evaluate_and_probe(
        job_name=args.job_name,
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        eval_dataset=args.eval_dataset,
        layout=args.layout,
        indexing=args.indexing,
        data_dir=args.data_dir,
        out_jsonl=args.out,
        max_new_tokens=args.max_new_tokens,
        answer_mode=args.answer_mode,
        eval_seeds=seeds,
        probe_attention=not args.no_probe,
        position_gap=args.position_gap,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
