"""JAM anchor weighting and causal latent prediction."""
import torch

def coverage_weights(start, stride, length, lag):
    """Inverse number of all-start windows containing each horizon-h anchor."""
    if int(stride) < 1 or not 1 <= int(lag) < int(length):
        raise ValueError("coverage lag must fit within the source sequence")
    slots = length - lag
    anchors = int(start) + torch.arange(slots) * int(stride)
    return (
        1.0
        / (anchors.div(int(stride), rounding_mode="floor") + 1).clamp_max(slots).float()
    )


def balanced_context_weights(batch, valid, max_context, factor=1.0):
    """Uniform (physical anchor, available context), including capped duplicates.

    At physical anchor t there are c=min(floor(t/s)+1,n) possible window
    starts. Context h<K occurs once; h=K occurs c-K+1 times. Weight each
    occurrence by 1/(min(c,K)*multiplicity), then apply horizon mass factor.
    """
    n = valid.shape[1]
    device = valid.device
    starts = batch["start_idx"].to(device)[:, None]
    stride = batch["sample_stride"].to(device).reshape(-1, 1)
    j = torch.arange(n, device=device)[None, :]
    c = (starts.div(stride, rounding_mode="floor") + j + 1).clamp_max(n)
    C = c.clamp_max(max_context)
    multiplicity = torch.where(
        j + 1 >= max_context, (c - max_context + 1).clamp_min(1), 1
    )
    return torch.as_tensor(factor, device=device) * 1.0 / (C * multiplicity).float()


def latent_horizon_targets(z, batch, lag):
    """Live cumulative displacement; exclude invalid/cross-episode intervals.

    Far-horizon targets require future observations, not longer action labels.
    Check intermediate frames too, so equal endpoint IDs cannot hide a boundary.
    """
    if not 1 <= lag < z.shape[1]:
        raise ValueError("latent horizon must fit within the sequence")
    frames = batch["seq_valid_mask"].bool()
    valid = frames.unfold(1, lag + 1, 1).all(-1)
    if batch.get("episode_ids") is not None:
        ids = batch["episode_ids"].unfold(1, lag + 1, 1)
        valid &= (ids == ids[..., :1]).all(-1)
    if batch.get("pad_mask") is not None:
        valid &= batch["pad_mask"].bool().unfold(1, lag, 1).all(-1)
    valid &= batch.get(
        "entity_valid", torch.ones(z.shape[0], 1, device=z.device, dtype=torch.bool)
    ).all(-1, keepdim=True)
    delta = z[:, lag:].float() - z[:, :-lag].float()
    return delta.masked_fill(~valid[..., None], 0), valid


def horizon_targets(z, batch, lag, action_steps):
    """Live interval displacement with complete native-action supervision."""
    delta, valid = latent_horizon_targets(z, batch, lag)
    valid &= batch["action_valid"][:, : valid.shape[1], :action_steps].all(-1)
    return delta.masked_fill(~valid[..., None], 0), valid


def causal_world_hidden(predictor, z, batch, valid, *, actions, action_mask):
    """One teacher-forced causal sequence; every valid position predicts next z.

    Actions stay local to each state's outgoing native interval. Causal state
    attention can relay past conditions, never future observations or actions.
    """
    n = valid.shape[1]
    frames = batch["seq_valid_mask"][:, :n].bool()
    times = batch["frame_time"][:, :n].float()
    metadata = dict(state_time=(times - times[:, :1]).masked_fill(~frames, 0),
                    state_valid=frames)
    if batch.get("episode_ids") is not None:
        metadata["episode_ids"] = batch["episode_ids"][:, :n]
    if getattr(predictor, "physical_time", False):
        metadata["action_time"] = batch["action_time"][:, :n, :actions.shape[-2]]
    mask = action_mask[:, :n].bool() & frames[..., None]
    hidden = predictor.encode_world_history(
        z[:, :n], actions=actions[:, :n].masked_fill(~mask[..., None], 0),
        action_mask=mask, **metadata)
    return hidden.masked_fill(~valid[..., None], 0) + hidden.sum() * 0


def weighted_anchor_mean(values, valid, weights):
    """Unbiased all-start objective: sum weights / B, never self-normalize."""
    if values.shape[:2] != valid.shape:
        raise ValueError("loss and validity shapes disagree")
    token = values.float().flatten(2).mean(-1) if values.ndim > 2 else values.float()
    return (token.masked_fill(~valid, 0) * weights.to(token)).sum() / valid.shape[0]


def causal_policy_hidden(
    predictor,
    z,
    batch,
    valid,
    *,
    max_context,
    training,
    text_tokens,
    text_mask,
    shared=False,
):
    n = valid.shape[1]
    if max_context != n:
        raise ValueError("Shared-prefix optimization is restricted to K=n")
    frames = batch["seq_valid_mask"][:, :n].bool()
    times = batch["frame_time"][:, :n].float()
    times = (times - times[:, :1]).masked_fill(~frames, 0)
    kwargs = dict(state_time=times, state_valid=frames, context_window=n)
    if batch.get("episode_ids") is not None:
        kwargs["episode_ids"] = batch["episode_ids"][:, :n]
    h = predictor._encode_history(z[:, :n], text_tokens, text_mask, **kwargs)
    output = h.masked_fill(~valid[..., None], 0) + h.sum() * 0
    lengths = (torch.arange(n, device=z.device)[None, :] + 1).expand_as(valid)[valid]
    return output, lengths
