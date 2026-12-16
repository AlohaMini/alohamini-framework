"""Prepare and read the released DPC ragged umT5 language cache."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ._vendor.lang_cache import SpmTokenizer, lang_key, write_lang_cache

ENCODER = "google/umt5-xxl"
FILES = ("meta.json", "texts.json", "pooled.npy", "tokens.npy", "offsets.npy")


def language_batch(cache, tasks, device):
    if (
        cache.model != ENCODER
        or cache.dim != 4096
        or not cache.has_tokens
        or cache.max_tokens < 128
    ):
        raise ValueError("DPC needs a google/umt5-xxl token cache with 128 positions")
    tokens = torch.zeros(len(tasks), 128, cache.dim, dtype=torch.float32)
    mask = torch.zeros(len(tasks), 128, dtype=torch.bool)
    for i, task in enumerate(tasks):
        row = cache.row(lang_key(task))
        if row is None:
            raise ValueError(f"Instruction missing from the DPC language cache: {task!r}")
        values = cache.token_rows(row)[:128]
        if not len(values):
            raise ValueError("DPC task has no language tokens")
        tokens[i, : len(values)] = torch.from_numpy(values.copy())
        mask[i, : len(values)] = True
    return dict(
        lang_tokens=tokens.to(device), lang_mask=mask.to(device), lang_valid=mask.any(1).to(device)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from transformers import UMT5EncoderModel

    keys = list(dict.fromkeys(lang_key(task) for task in args.task))
    if not all(keys):
        parser.error("Instructions must be nonempty")
    if args.output.exists():
        parser.error("Output directory already exists")
    tokenizer = SpmTokenizer(ENCODER, args.encoder / "spiece.model")
    enc = (
        UMT5EncoderModel.from_pretrained(args.encoder, local_files_only=True).eval().to(args.device)
    )
    rows = []
    with torch.inference_mode():
        for task in keys:
            ids, mask = tokenizer.batch([task], 128)
            h = enc(
                input_ids=ids.to(args.device), attention_mask=mask.to(args.device)
            ).last_hidden_state
            rows.append(h[0, : int(mask.sum())].float().cpu().numpy())
    write_lang_cache(
        args.output,
        keys=keys,
        pooled=np.stack([v.mean(0) for v in rows]),
        tokens=rows,
        model=ENCODER,
        max_tokens=128,
    )


if __name__ == "__main__":
    main()
