"""Merge a LoRA adapter into its base model and save the full model (compute node only).

    python -m uh.merge --base /model-weights/Qwen3.5-4B --adapter <adapter dir> --out <dir>
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_aux_files(base: str, out: str) -> None:
    """Copy the base model's small config files that `save_pretrained` does not write (processor
    and chat-template files; vLLM needs them to load Gemma). Never overwrites, never copies weights."""
    for src in Path(base).iterdir():
        if src.is_file() and src.suffix in (".json", ".jinja") and not (Path(out) / src.name).exists():
            shutil.copy(src, Path(out) / src.name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--copy-aux", action="store_true",
                   help="also copy the base model's processor/chat-template files (Gemma)")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    if args.copy_aux:
        copy_aux_files(args.base, args.out)
    print(f"merged {args.adapter} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
