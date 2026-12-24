#!/usr/bin/env python3
"""Compare Qwen4 tokenizer paths on the recorded FlashCUA workload.

The audit uses the same one-message, mixed text/image content shape as
ril/ril_replay.py. It records rendered text, token IDs, special-token counts,
and image placeholder positions for each selected step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

SPECIAL = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<think>",
    "</think>",
)


def token_ids(output):
    if hasattr(output, "keys"):
        output = output["input_ids"]
    if output and isinstance(output[0], (list, tuple)):
        output = output[0]
    return [int(value) for value in output]


def messages(step):
    content = []
    for kind, value in step["segments"]:
        if kind == "t":
            content.append({"type": "text", "text": value})
        else:
            content.append({"type": "image", "image": None})
    return [{"role": "user", "content": content}]


def audit_model(name, path, steps, template):
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), trust_remote_code=True, use_fast=False
    )
    tokenizer.chat_template = template
    special_ids = {
        token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL
    }
    records = []
    for episode, step_index, step in steps:
        ids = token_ids(
            tokenizer.apply_chat_template(
                messages(step), tokenize=True, add_generation_prompt=True
            )
        )
        records.append(
            {
                "episode": episode,
                "step": step_index,
                "prompt_text": tokenizer.decode(ids, skip_special_tokens=False),
                "prompt_token_ids": ids,
                "prompt_token_count": len(ids),
                "special_token_counts": {
                    token: ids.count(token_id)
                    for token, token_id in special_ids.items()
                },
                "image_positions": [
                    index for index, value in enumerate(ids)
                    if value == special_ids["<|image_pad|>"]
                ],
            }
        )
    return {
        "name": name,
        "path": str(path),
        "special_token_ids": special_ids,
        "steps": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", default="ril/workload/workload.json")
    parser.add_argument("--native", default="models/hf/RadixArk__Qwen4-35B-A3B-NVFP4")
    parser.add_argument("--mixed", default=".local/v1-serving-model/Qwen4-35B-A3B")
    parser.add_argument("--template", default="ril/passthrough.jinja")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--out", default="q4/out/runs/tokenizer_audit")
    args = parser.parse_args()

    root = Path.cwd()
    workload = json.loads(Path(args.workload).read_text())
    selected = []
    for episode, item in enumerate(workload["episodes"][: args.episodes]):
        for step_index, step in enumerate(item["steps"][: args.turns]):
            selected.append((episode, step_index, step))
    template = Path(args.template).read_text()
    result = {
        "format": "flashcua-tokenizer-audit-v1",
        "template": str(Path(args.template).resolve()),
        "workload": str(Path(args.workload).resolve()),
        "step_count": len(selected),
        "models": {
            "native": audit_model("native", Path(args.native), selected, template),
            "mixed": audit_model("mixed", Path(args.mixed), selected, template),
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    summary = []
    for name, model in result["models"].items():
        counts = [step["prompt_token_count"] for step in model["steps"]]
        summary.append(
            {
                "name": name,
                "steps": len(counts),
                "prompt_tokens_min": min(counts),
                "prompt_tokens_median": sorted(counts)[len(counts) // 2],
                "prompt_tokens_max": max(counts),
            }
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
