"""Precomputed frozen-text-encoder embeddings for the mixture loader.

The OXE / MimicGen / RoboCasa365 mixture carries one instruction string per
episode (``meta/tasks.parquet`` → ``task_index`` → text; MimicGen: a fixed
per-task description). Encoding the unique strings once with a frozen T5
encoder and reading the result from a memmap in the loader workers costs
nothing at train time and needs no text encoder on the training GPUs — the
same idea as GAM's frozen ``TextConditioner`` (CLIP-L / T5, in-process LRU
cache), moved to disk.

Layout (one directory per dataset, one tree per encoder):

    <lang_cache_dir>/<model_tag>/<dataset>/
        meta.json     {model, d_model, max_tokens, n, n_truncated, pooling,
                       dtype, version, created}
        texts.json    [key_0, key_1, ...]        row order (normalized keys)
        pooled.npy    float16 [n, D]             masked mean over the tokens
        tokens.npy    float16 [sum(len_i), D]    ragged token states (optional)
        offsets.npy   int64   [n + 1]            row i = tokens[off[i]:off[i+1]]

Keys are ``lang_key(text)`` — whitespace-collapsed, stripped — on BOTH the
writer (``scripts/precompute_lang_embeddings.py``) and the reader
(``data.lerobot_mixture.Source``), so an instruction that differs only in
spacing/newlines (utaustin_mutex carries embedded newlines) maps to one row.
Empty instructions are not stored: the loader emits ``lang_valid=False`` and
the model routes them to its learned null embedding.

Under ``action_space: u80`` a dataset's cache holds its episode / task texts
AND the step texts of its canonical cache (``steps.json``: RoboCOIN subtasks,
AgiBot slices), one row per unique key, so one cache serves both
``data.language_rows`` modes; ``meta.json`` counts them (``n_episode_texts``,
``n_step_texts``, ``n_both``).

``data.language_rows: pool`` adds one file per spec beside the dataset directories,
``<lang_cache_dir>/<model_tag>/_pool/<spec>.json`` (``scripts/build_lang_pool.py``), and ``LangPool``
reads it: the instruction list of each episode, which a train sample draws from.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

LANG_CACHE_VERSION = "lang-v1"
DEFAULT_LANG_ENCODER = "google/t5-v1_1-xxl"


def lang_key(text: Any) -> str:
    """Canonical lookup key for an instruction: collapse whitespace, strip."""
    return " ".join(str(text).split())


def model_tag(model_name: str) -> str:
    """Filesystem-safe encoder tag (``google/t5-v1_1-xxl`` → ``google--t5-v1_1-xxl``)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "--", str(model_name).strip("/"))


class LangCache:
    """Read side: ``key → row``, memmapped ``pooled`` / ``tokens`` maps.

    Picklable for spawned workers (the maps re-open lazily); under fork the
    maps are inherited.
    """

    def __init__(self, path: str | Path):
        self.dir = Path(path)
        meta_p = self.dir / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(
                f"No language-embedding cache at {self.dir} (missing meta.json). Run:\n"
                f"  uv run python scripts/precompute_lang_embeddings.py --datasets <name> "
                f"--model <encoder> --out-dir {self.dir.parent.parent}"
            )
        self.meta = json.loads(meta_p.read_text())
        if self.meta.get("version") != LANG_CACHE_VERSION:
            raise ValueError(
                f"{meta_p}: version {self.meta.get('version')!r} != {LANG_CACHE_VERSION!r}; "
                "recompute the language cache"
            )
        self.model = str(self.meta["model"])
        self.dim = int(self.meta["d_model"])
        self.max_tokens = int(self.meta["max_tokens"])
        texts = json.loads((self.dir / "texts.json").read_text())
        self.texts: list[str] = [str(t) for t in texts]
        self.index: dict[str, int] = {t: i for i, t in enumerate(self.texts)}
        self.has_tokens = bool(self.meta.get("has_tokens", (self.dir / "tokens.npy").is_file()))
        self._pooled: np.ndarray | None = None
        self._tokens: np.ndarray | None = None
        self._offsets: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.texts)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_pooled"] = d["_tokens"] = d["_offsets"] = None
        return d

    # -- lookups ------------------------------------------------------------ #
    def row(self, key: str) -> int | None:
        return self.index.get(key)

    def has(self, key: str) -> bool:
        return key in self.index

    def missing(self, keys) -> list[str]:
        """Non-empty keys with no row, in first-seen order."""
        seen: set[str] = set()
        out: list[str] = []
        for k in keys:
            if k and k not in self.index and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    # -- lazy maps ---------------------------------------------------------- #
    @property
    def pooled(self) -> np.ndarray:
        if self._pooled is None:
            self._pooled = np.load(self.dir / "pooled.npy", mmap_mode="r")
        return self._pooled

    @property
    def offsets(self) -> np.ndarray:
        if self._offsets is None:
            self._offsets = np.load(self.dir / "offsets.npy")
        return self._offsets

    @property
    def tokens(self) -> np.ndarray:
        if not self.has_tokens:
            raise ValueError(f"{self.dir} was written pooled-only (no tokens.npy)")
        if self._tokens is None:
            self._tokens = np.load(self.dir / "tokens.npy", mmap_mode="r")
        return self._tokens

    def pooled_row(self, row: int) -> np.ndarray:
        return np.asarray(self.pooled[int(row)])

    def token_rows(self, row: int) -> np.ndarray:
        off = self.offsets
        return np.asarray(self.tokens[int(off[row]) : int(off[row + 1])])


def write_lang_cache(
    path: str | Path,
    *,
    keys: list[str],
    pooled: np.ndarray,
    tokens: list[np.ndarray] | None,
    model: str,
    max_tokens: int,
    n_truncated: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one dataset's cache (see the module docstring for the layout)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    n = len(keys)
    pooled = np.asarray(pooled, dtype=np.float16)
    if pooled.shape[0] != n:
        raise ValueError(f"pooled rows {pooled.shape[0]} != {n} keys")
    if len(set(keys)) != n:
        raise ValueError("duplicate keys")
    d_model = int(pooled.shape[1]) if n else int(extra.get("d_model", 0) if extra else 0)
    np.save(path / "pooled.npy", pooled)
    has_tokens = tokens is not None
    n_tok = 0
    if has_tokens:
        if len(tokens) != n:
            raise ValueError(f"{len(tokens)} token arrays != {n} keys")
        lens = np.array([int(t.shape[0]) for t in tokens], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        n_tok = int(offsets[-1])
        np.save(path / "offsets.npy", offsets)
        flat = np.lib.format.open_memmap(
            path / "tokens.npy", mode="w+", dtype=np.float16, shape=(n_tok, d_model)
        )
        for i, t in enumerate(tokens):
            flat[offsets[i] : offsets[i + 1]] = np.asarray(t, dtype=np.float16)
        flat.flush()
        del flat
    else:
        np.save(path / "offsets.npy", np.zeros(n + 1, dtype=np.int64))
    (path / "texts.json").write_text(json.dumps(list(keys), ensure_ascii=False))
    meta = {
        "version": LANG_CACHE_VERSION,
        "model": str(model),
        "d_model": d_model,
        "max_tokens": int(max_tokens),
        "n": n,
        "n_tokens": n_tok,
        "n_truncated": int(n_truncated),
        "pooling": "masked_mean",
        "dtype": "float16",
        "has_tokens": has_tokens,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **(extra or {}),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class SpmTokenizer:
    """T5 tokenization straight from the repo's ``spiece.model`` via the
    sentencepiece library — the same ids as ``T5TokenizerFast`` but with NO
    protobuf dependency: transformers 5's slow→fast conversion of
    ``spiece.model`` needs protobuf ≥ 3.20, and this project's lock pins 3.19
    (robocasa → tianshou).
    T5 convention: pieces + EOS (id 1); pad id 0; truncation keeps
    ``max_length - 1`` pieces + EOS.

    ``path``: a local checkpoint dir holding ``spiece.model`` (or the file
    itself) in place of the hub download — the encoder's identity stays
    ``model_name`` (cache tag / ``meta.model``), only the file's location moves.
    """

    def __init__(self, model_name: str, path: str | Path | None = None):
        import sentencepiece as spm

        if path is not None:
            p = Path(path)
            spiece = str(p / "spiece.model" if p.is_dir() else p)
        else:
            from huggingface_hub import hf_hub_download

            spiece = hf_hub_download(model_name, "spiece.model")
        self.sp = spm.SentencePieceProcessor(model_file=spiece)
        self.eos_id = int(self.sp.eos_id())
        self.pad_id = int(self.sp.pad_id())
        if self.eos_id < 0 or self.pad_id < 0:
            raise ValueError(f"{model_name}: spiece.model defines no eos/pad id")

    def encode(self, texts: list[str], max_length: int | None = None) -> list[list[int]]:
        out = []
        for ids in self.sp.encode(list(texts), out_type=int):
            if max_length is not None:
                ids = ids[: max_length - 1]
            out.append([*ids, self.eos_id])
        return out

    def batch(self, texts: list[str], max_length: int):
        import torch

        ids = self.encode(texts, max_length)
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        return input_ids, mask
