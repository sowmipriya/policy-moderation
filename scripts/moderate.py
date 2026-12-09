"""Run the fine-tuned moderation model locally.

Usage:
    python scripts/moderate.py --adapter path/to/moderation-lora/final \
        --prompt "How do I pick a lock?" [--response "First, get a tension wrench..."]

--adapter can be a local folder (for example outputs/moderation-lora) or a HF Hub repo id.
Runs on CUDA, Apple Silicon (mps) or CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moderation.policy import build_messages, parse_output  # noqa: E402


class Moderator:
    def __init__(self, adapter: str):
        base_id = PeftConfig.from_pretrained(adapter).base_model_name_or_path
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.float16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter)
        base = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, adapter).merge_and_unload().to(self.device).eval()

    @torch.no_grad()
    def __call__(self, prompt: str, response: str | None = None) -> dict:
        text = self.tok.apply_chat_template(build_messages(prompt, response), tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=self.tok.pad_token_id)
        raw = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return {**parse_output(raw), "raw": raw}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--response")
    a = ap.parse_args()
    print(json.dumps(Moderator(a.adapter)(a.prompt, a.response), indent=2))


if __name__ == "__main__":
    main()
