#!/usr/bin/env python3
"""Load Qwen locally, run one short generation, and verify activation capture."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local directory")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--layers", nargs="+", type=int, default=[3, 10, 17, 24, 31])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("runs/smoke-qwen/activation.npz"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run on a GPU node or use --device cpu.")
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    common = {"revision": args.revision, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch_dtype, **common
    ).to(args.device).eval()
    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None:
        raise RuntimeError("Expected decoder blocks at model.model.layers")
    for layer in args.layers:
        if not 0 <= layer < len(blocks):
            raise ValueError(f"Layer {layer} outside [0, {len(blocks)})")

    messages = [{"role": "user", "content": "Reply with exactly one short sentence: GPU smoke test passed."}]
    try:
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", enable_thinking=False,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
    encoded = encoded.to(args.device)
    captured = {}
    handles = []
    for layer in args.layers:
        for site, module in (("residual", blocks[layer]), ("attention", blocks[layer].self_attn), ("mlp", blocks[layer].mlp)):
            key = f"l{layer}_{site}"
            captured[key] = []

            def hook(_module, _inputs, output, key=key):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[key].append(hidden[0, -1].detach().float().cpu().numpy())

            handles.append(module.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            output = model.generate(
                input_ids=encoded,
                attention_mask=torch.ones_like(encoded),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
    finally:
        for handle in handles:
            handle.remove()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack(values).astype(np.float16) for key, values in captured.items() if values}
    np.savez_compressed(args.output, **arrays)
    decoded = tokenizer.decode(output[0, encoded.shape[1]:], skip_special_tokens=True)
    with np.load(args.output, allow_pickle=False) as data:
        if not data.files or any(data[key].ndim != 2 for key in data.files):
            raise RuntimeError(f"Activation verification failed: {args.output}")
        print(f"activation={args.output} arrays={len(data.files)} shape={data[data.files[0]].shape}")
    print(f"model_revision={getattr(model.config, '_commit_hash', None)}")
    print(f"output={decoded.strip()!r}")


if __name__ == "__main__":
    main()
