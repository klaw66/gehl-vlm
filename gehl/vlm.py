"""Qwen2.5-VL inference for facade grading (written from scratch for this project)."""
import json
import re

import torch
from PIL import Image

from .prompts import CONDITIONS, FEWSHOT_INTRO, FEWSHOT_QUERY

GRADES = ["A", "B", "C", "D", "E"]
GRADE_SCORE = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_vlm(model_id, device="cuda:0", max_pixels=640 * 480):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
    ).eval()
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28 // 4, max_pixels=max_pixels)
    processor.tokenizer.padding_side = "left"
    return model, processor


def _image_msg(path):
    return {"type": "image", "image": Image.open(path).convert("RGB")}


def build_messages(path, condition, fewshot_examples=None):
    if condition == "fewshot":
        content = [{"type": "text", "text": FEWSHOT_INTRO}]
        for ex in fewshot_examples:
            content += [_image_msg(ex["path"]), {"type": "text", "text": "Answer: " + json.dumps(ex["answer"])}]
        content += [_image_msg(path), {"type": "text", "text": FEWSHOT_QUERY}]
    else:
        content = [_image_msg(path), {"type": "text", "text": CONDITIONS[condition]}]
    return [{"role": "user", "content": content}]


@torch.inference_mode()
def generate_batch(model, processor, batch_messages, max_new_tokens=160):
    from qwen_vl_utils import process_vision_info

    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
    images, _ = process_vision_info(batch_messages)
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)


def parse_output(raw):
    """Parse the VLM's JSON. Never silently drops: returns parse_ok=False on failure."""
    rec = {"parse_ok": False, "facade_visible": None, "grade": None, "transparency": None,
           "blank_wall": None, "reason": None}
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return rec
    s = m.group(0)
    s = re.sub(r"//[^\n]*", "", s)            # strip comments the model might copy from the schema
    s = re.sub(r",\s*([}\]])", r"\1", s)      # trailing commas
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return rec
    if not isinstance(d, dict):
        return rec
    g = d.get("grade")
    g = g.strip().upper()[:1] if isinstance(g, str) and g.strip() else None
    fv = d.get("facade_visible")
    rec.update(
        parse_ok=isinstance(fv, bool) and (g in GRADES or fv is False),
        facade_visible=fv if isinstance(fv, bool) else None,
        grade=g if g in GRADES else None,
        transparency=d.get("transparency") if d.get("transparency") in ("low", "medium", "high") else None,
        blank_wall=d.get("blank_wall") if isinstance(d.get("blank_wall"), bool) else None,
        reason=str(d.get("reason", ""))[:300],
    )
    return rec
