"""Q-Planning DINOv2/T5 chunk critic from the authors' LeRobot release."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from alohamini.learning.processor import (
    IMAGENET_MEAN as _IMAGENET_MEAN,
)
from alohamini.learning.processor import (
    IMAGENET_STD as _IMAGENET_STD,
)

from .configuration import QFunctionConfig


class DINOv2ImagePreprocessor:
    """Resize + ImageNet-normalise a batch of images for DINOv2.

    Not an ``nn.Module``: it holds no learnable parameters, only lazily-created
    buffers for mean/std (moved onto the correct device on first call).
    """

    def __init__(self, resize_h: int, resize_w: int):
        self.resize_h = int(resize_h)
        self.resize_w = int(resize_w)
        self._mean: Tensor | None = None
        self._std: Tensor | None = None

    def _lazy_buffers(self, ref: Tensor) -> tuple[Tensor, Tensor]:
        if self._mean is None or self._mean.device != ref.device or self._mean.dtype != ref.dtype:
            self._mean = torch.tensor(_IMAGENET_MEAN, device=ref.device, dtype=ref.dtype).view(
                1, 3, 1, 1
            )
            self._std = torch.tensor(_IMAGENET_STD, device=ref.device, dtype=ref.dtype).view(
                1, 3, 1, 1
            )
        return self._mean, self._std

    def __call__(self, images: Tensor) -> Tensor:
        if images.dim() != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) images, got shape {tuple(images.shape)}")
        if images.shape[-2] != self.resize_h or images.shape[-1] != self.resize_w:
            images = F.interpolate(
                images,
                size=(self.resize_h, self.resize_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        mean, std = self._lazy_buffers(images)
        return (images - mean) / std


class _DINOv2FinetunableBackbone(nn.Module):
    """HF DINOv2 wrapper that returns patch tokens with autograd on.

    Input preprocessing (resize + ImageNet normalisation) is expected to be
    applied *before* this module on the GPU — the HF AutoImageProcessor is NOT
    used since it goes through PIL and breaks the autograd path.
    """

    def __init__(self, model_name: str, freeze: bool = False):
        super().__init__()
        try:
            from transformers import AutoModel  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "transformers is required for DINOv2FinetunableBackbone; install 'transformers'."
            ) from e
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.hidden_size = int(self.model.config.hidden_size)
        self.patch_size = int(self.model.config.patch_size)
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, pixel_values: Tensor) -> Tensor:
        """(B*V, 3, H, W) → (B*V, N_patches, D_hidden) — CLS token stripped."""
        outs = self.model(pixel_values=pixel_values)
        return outs.last_hidden_state[:, 1:, :]


# ── T5 text encoder (frozen) ──────────────────────────────────────────────────


class T5TextEncoder(nn.Module):
    """Frozen T5 encoder that maps task strings to token embeddings.

    Uses a lazy per-string cache: with ~130 unique LIBERO tasks the cache
    fills quickly and all subsequent lookups are free.

    Input  : list[str] of length B (one task description per batch element)
    Output : (B, seq_len, hidden_size) float tensor on the requested device
    """

    def __init__(self, model_name: str):
        super().__init__()
        try:
            from transformers import T5EncoderModel, T5Tokenizer  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "transformers is required for T5TextEncoder; install 'transformers'."
            ) from e
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = T5EncoderModel.from_pretrained(model_name, local_files_only=True)
        self.hidden_size: int = int(self.model.config.d_model)
        for p in self.model.parameters():
            p.requires_grad = False
        # Cache: text string → (seq_len, hidden_size) CPU tensor
        self._cache: dict[str, Tensor] = {}

    @torch.no_grad()
    def encode(self, texts: list[str], device: torch.device | str) -> Tensor:
        """Encode a batch of strings, using the cache where possible.

        Returns (B, seq_len, hidden_size) on ``device``.
        """
        unique = list(dict.fromkeys(texts))  # preserve order, deduplicate
        missing = [t for t in unique if t not in self._cache]
        if missing:
            enc = self.tokenizer(
                missing, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            attention_mask = enc["attention_mask"].to(input_ids.device)
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = out.last_hidden_state.cpu()  # (N_missing, seq_len, D)
            for i, text in enumerate(missing):
                self._cache[text] = embeddings[i, : int(attention_mask[i].sum())].clone()

        # Gather batch in original order; pad to common seq_len
        seqs = [self._cache[t] for t in texts]
        max_len = max(s.shape[0] for s in seqs)
        padded = torch.zeros(len(texts), max_len, self.hidden_size)
        for i, s in enumerate(seqs):
            padded[i, : s.shape[0]] = s
        return padded.to(device=device)

    def forward(self, texts: list[str], device: torch.device | str) -> Tensor:
        return self.encode(texts, device)


# ── HL-Gauss two-hot target + decode ─────────────────────────────────────────


def _two_hot_target(values: Tensor, bin_centers: Tensor, sigma: float) -> Tensor:
    """Gaussian-smoothed two-hot encoding of scalar targets over a bin grid."""
    values = values.clamp(bin_centers[0], bin_centers[-1]).unsqueeze(-1)  # (B, 1)
    d = (bin_centers.unsqueeze(0) - values) / sigma
    logits = -0.5 * d.pow(2)
    logits = logits - logits.max(dim=-1, keepdim=True).values
    probs = torch.exp(logits)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _expected_value(logits: Tensor, bin_centers: Tensor) -> Tensor:
    """E[bins · softmax(logits)] — scalar expectation of the categorical head."""
    probs = F.softmax(logits, dim=-1)
    return (probs * bin_centers).sum(dim=-1)


# ── Transformer decoder body (self-contained) ────────────────────────────────


def _get_activation(name: str):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    raise ValueError(f"unknown activation: {name}")


class _DecoderLayer(nn.Module):
    def __init__(self, config: QFunctionConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            config.dim_model, config.n_heads, dropout=config.dropout
        )
        self.cross_attn = nn.MultiheadAttention(
            config.dim_model, config.n_heads, dropout=config.dropout
        )
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)
        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.norm3 = nn.LayerNorm(config.dim_model)
        self.dropout_ffn = nn.Dropout(config.dropout)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)
        self.pre_norm = config.pre_norm
        self.activation = _get_activation(config.feedforward_activation)

    @staticmethod
    def _maybe_add(x: Tensor, p: Tensor | None) -> Tensor:
        return x if p is None else x + p

    def forward(self, queries, context, query_pos=None, context_pos=None):
        # Self-attention
        x = queries
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self._maybe_add(x, query_pos)
        x = self.self_attn(q, k, value=x)[0]
        x = skip + self.dropout1(x)
        if not self.pre_norm:
            x = self.norm1(x)

        # Cross-attention
        skip = x
        if self.pre_norm:
            x = self.norm2(x)
        q = self._maybe_add(x, query_pos)
        k = self._maybe_add(context, context_pos)
        x = self.cross_attn(query=q, key=k, value=context)[0]
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)

        # FFN
        skip = x
        if self.pre_norm:
            x = self.norm3(x)
        x = self.linear2(self.dropout_ffn(self.activation(self.linear1(x))))
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x


class DINOv2ImageEncoder(nn.Module):
    """Live DINOv2 front-end: raw images → cross-attention context tokens.

    Input  : (B, V, 3, H, W) float images in [0, 1]-ish range
    Output : (V * N_patches, B, dim_model) context for the decoder
    """

    def __init__(self, config: QFunctionConfig):
        super().__init__()
        self.config = config
        self.image_preprocessor = DINOv2ImagePreprocessor(
            config.image_resize_h, config.image_resize_w
        )
        self.backbone = _DINOv2FinetunableBackbone(
            config.dino_model_name, freeze=config.freeze_backbone
        )
        if self.backbone.hidden_size != config.dim_model:
            self.backbone_proj = nn.Linear(self.backbone.hidden_size, config.dim_model)
        else:
            self.backbone_proj = nn.Identity()
        self.view_embed = nn.Embedding(len(config.camera_keys), config.dim_model)
        # Pre-register patch positional embedding with known shape so it survives checkpoint
        # save/load. DINOv2 patch_size=14; N_patches = (H/14)*(W/14).
        V = len(config.camera_keys)
        N_patches = (config.image_resize_h // self.backbone.patch_size) * (
            config.image_resize_w // self.backbone.patch_size
        )
        pe = nn.Parameter(torch.zeros(V, N_patches, config.dim_model))
        nn.init.normal_(pe, std=0.02)
        self._patch_pos_embed = pe

    def forward(self, images: Tensor) -> Tensor:
        B, V, C, H, W = images.shape
        flat = images.reshape(B * V, C, H, W)
        flat = self.image_preprocessor(flat)
        tokens = self.backbone(flat)  # (B*V, N_patches, D_hidden)
        tokens = self.backbone_proj(tokens)
        N_patches = tokens.shape[1]

        if N_patches != self._patch_pos_embed.shape[1]:
            raise ValueError("DINOv2 patch geometry differs from the saved Q-function")
        view_ids = torch.arange(V, device=tokens.device)
        view_vec = self.view_embed(view_ids).unsqueeze(1).expand(V, N_patches, -1)
        pos = self._patch_pos_embed + view_vec

        tokens = tokens.view(B, V, N_patches, -1)
        tokens = tokens + pos.unsqueeze(0)
        tokens = tokens.reshape(B, V * N_patches, -1)
        return tokens.transpose(0, 1).contiguous()


class QFunction(nn.Module):
    """Q_θ(s_t, a_{t:t+h}, l) as a categorical histogram over ``num_bins`` bins."""

    def __init__(self, config: QFunctionConfig, action_dim_effective: int, t5_hidden_size: int = 0):
        super().__init__()
        self.config = config
        self.action_dim_effective = action_dim_effective

        self.image_encoder = DINOv2ImageEncoder(config)

        # Optional text projection: T5 hidden_size → dim_model
        self.use_text = config.use_text_conditioning and t5_hidden_size > 0
        if self.use_text:
            self.text_proj = nn.Linear(t5_hidden_size, config.dim_model)

        self.action_proj = nn.Linear(action_dim_effective, config.dim_model)
        self.query_pos_embed = nn.Parameter(torch.zeros(config.h, config.dim_model))
        nn.init.normal_(self.query_pos_embed, std=0.02)

        if config.pool == "cls":
            self.cls_query = nn.Parameter(torch.zeros(1, config.dim_model))
            nn.init.normal_(self.cls_query, std=0.02)

        self.layers = nn.ModuleList([_DecoderLayer(config) for _ in range(config.n_decoder_layers)])
        self.out_norm = nn.LayerNorm(config.dim_model)

        self.head = nn.Sequential(
            nn.Linear(config.dim_model, config.dim_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_model, config.num_bins),
        )

        for p in self.layers.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_context(self, images: Tensor, text_tokens: Tensor | None = None) -> Tensor:
        """Encode image (and optional text) into cross-attention context tokens.

        Returns (S, B, D) context for use with forward_with_context().
        Separating encoding from action scoring enables reuse across N planning candidates.
        """
        context = self.image_encoder(images)  # (S_img, B, D)
        if self.use_text and text_tokens is not None:
            text_ctx = self.text_proj(text_tokens)  # (B, T_text, D)
            text_ctx = text_ctx.transpose(0, 1).contiguous()  # (T_text, B, D)
            context = torch.cat([text_ctx, context], dim=0)  # (T_text + S_img, B, D)
        return context

    def forward_with_context(self, context: Tensor, action_chunk: Tensor) -> Tensor:
        """Score action chunks using pre-encoded context — skips image encoder.

        context      : (S, B, D) from encode_context(); B must match action_chunk B
        action_chunk : (B, h, action_dim)
        Returns      : (B, num_bins) logits
        """
        B, h, _ = action_chunk.shape
        queries = self.action_proj(action_chunk)  # (B, h, D)
        queries = queries.transpose(0, 1).contiguous()  # (h, B, D)
        query_pos = self.query_pos_embed.unsqueeze(1)  # (h, 1, D)
        if self.config.pool == "cls":
            cls = self.cls_query.unsqueeze(1).expand(-1, B, -1)
            queries = torch.cat([cls, queries], dim=0)
            cls_pos = torch.zeros(
                1, 1, self.config.dim_model, device=queries.device, dtype=queries.dtype
            )
            query_pos = torch.cat([cls_pos, query_pos], dim=0)
        x = queries
        for layer in self.layers:
            x = layer(x, context, query_pos=query_pos, context_pos=None)
        x = self.out_norm(x)
        pooled = x[0] if self.config.pool == "cls" else x.mean(dim=0)
        return self.head(pooled)

    def forward(
        self, images: Tensor, action_chunk: Tensor, text_tokens: Tensor | None = None
    ) -> Tensor:
        """
        images       : (B, V, 3, H, W)
        action_chunk : (B, h, action_dim)
        text_tokens  : (B, T_text, t5_hidden_size) or None
        Returns      : (B, num_bins) logits
        """
        B, h, _ = action_chunk.shape
        if h != self.config.h:
            raise ValueError(f"Expected action chunk length {self.config.h}, got {h}.")

        context = self.encode_context(images, text_tokens)  # (S, B, D)
        return self.forward_with_context(context, action_chunk)


# ── Policy wrapper (LeRobot PreTrainedPolicy) ────────────────────────────────
