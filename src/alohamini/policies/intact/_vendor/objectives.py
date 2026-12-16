"""INTACT adjacent prediction and shared local/goal action objective."""

import torch


def predict_adjacent_latents(model, embeddings, action_embeddings, history_size):
    """Predict every adjacent transition with at most ``history_size`` context.

    The short 1/2-frame prefixes are evaluated together. Remaining full-history
    windows are folded into the batch dimension, so an eight-frame N=3 window
    receives all seven Forward targets with only two Predictor calls.
    """
    transitions = embeddings.size(1) - 1
    if history_size < 2 or transitions < 1:
        raise ValueError("Forward training needs N>=2 and at least two frames")
    if embeddings.shape[:2] != action_embeddings.shape[:2]:
        raise ValueError("Embedding and action-embedding windows must match in B,T")

    prefix_length = min(history_size, transitions)
    prefix_predictions = model.predict(
        embeddings[:, :prefix_length], action_embeddings[:, :prefix_length]
    )
    if transitions == prefix_length:
        return prefix_predictions

    tail_indices = range(prefix_length, transitions)
    tail_embeddings = torch.cat(
        [
            embeddings[:, index - history_size + 1 : index + 1]
            for index in tail_indices
        ],
        dim=0,
    )
    tail_actions = torch.cat(
        [
            action_embeddings[:, index - history_size + 1 : index + 1]
            for index in tail_indices
        ],
        dim=0,
    )
    tail_predictions = model.predict(tail_embeddings, tail_actions)[:, -1]
    tail_predictions = tail_predictions.reshape(
        transitions - prefix_length, embeddings.size(0), embeddings.size(-1)
    ).transpose(0, 1)
    return torch.cat([prefix_predictions, tail_predictions], dim=1)


def construct_intents(
    embeddings: torch.Tensor, intent_mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct attached local intents and detached deployment intents."""
    current = embeddings[:, :-1]
    successor = embeddings[:, 1:]
    local = successor - current
    goal = embeddings[:, -1:].detach().expand_as(current)
    displacement = goal - current
    if intent_mode == "waypoint":
        remaining = torch.arange(
            current.size(1),
            0,
            -1,
            device=embeddings.device,
            dtype=embeddings.dtype,
        ).view(1, -1, 1)
        deployment = displacement / remaining
    elif intent_mode == "goal_displacement":
        deployment = displacement
    else:
        raise ValueError(f"Unknown intent mode: {intent_mode}")
    return local, deployment


def paired_intent_action_loss(
    model, embeddings, previous_actions, target_actions, cfg
):
    """Compute seven physical and seven paired deployment NLLs.

    Both conditions cover every adjacent transition in the eight-frame window,
    use the same demonstrated target action, and are folded into one Actor call.
    """
    local_weight = float(cfg.loss.intent.local_weight)
    goal_weight = float(cfg.loss.intent.goal_weight)
    total_weight = local_weight + goal_weight
    if total_weight <= 0:
        zero = embeddings.new_zeros(())
        return {
            "intent_loss": zero,
            "local_nll": zero,
            "goal_nll": zero,
            "local_mae": zero,
            "goal_mae": zero,
            "intent_mae": zero,
        }

    local_intent, goal_intent = construct_intents(embeddings, model.intent_mode)
    transition_count = local_intent.size(1)
    if transition_count < 1:
        raise ValueError("Actor training requires at least one transition")
    expected_action_shape = (embeddings.size(0), transition_count)
    if previous_actions.ndim != 3 or previous_actions.shape[:2] != expected_action_shape:
        raise ValueError(
            "Previous actions must have shape [B,T-1,A] for all physical transitions"
        )
    if target_actions.ndim != 3 or target_actions.shape != previous_actions.shape:
        raise ValueError(
            "Target actions must match the real previous-action tensor"
        )
    if not torch.isfinite(previous_actions).all() or not torch.isfinite(
        target_actions
    ).all():
        raise ValueError("Actor training pairs contain non-finite actions")

    current = embeddings[:, :-1]
    family_names = []
    family_rows = []
    family_row_counts = []
    if local_weight > 0:
        family_names.append("local")
        family_rows.append(
            (current, local_intent, previous_actions, target_actions)
        )
        family_row_counts.append(current.numel() // current.size(-1))
    if goal_weight > 0:
        family_names.append("goal")
        family_rows.append((current, goal_intent, previous_actions, target_actions))
        family_row_counts.append(current.numel() // current.size(-1))

    def fold(tensor):
        return tensor.reshape(-1, 1, tensor.size(-1))

    stats = model.action_nll(
        z=torch.cat([fold(row[0]) for row in family_rows], dim=0),
        intent=torch.cat([fold(row[1]) for row in family_rows], dim=0),
        previous_action=torch.cat([fold(row[2]) for row in family_rows], dim=0),
        target_action=torch.cat([fold(row[3]) for row in family_rows], dim=0),
        reduction="none",
    )

    nll_by_family = {
        name: values.mean()
        for name, values in zip(
            family_names,
            stats["nll"].split(family_row_counts, dim=0),
            strict=True,
        )
    }
    mae_by_family = {
        name: values.mean()
        for name, values in zip(
            family_names,
            stats["mae"].split(family_row_counts, dim=0),
            strict=True,
        )
    }
    zero = embeddings.new_zeros(())
    local_nll = nll_by_family.get("local", zero)
    goal_nll = nll_by_family.get("goal", zero)
    local_mae = mae_by_family.get("local", zero)
    goal_mae = mae_by_family.get("goal", zero)
    weighted_nll = local_weight * local_nll + goal_weight * goal_nll
    weighted_mae = local_weight * local_mae + goal_weight * goal_mae

    return {
        "intent_loss": weighted_nll,
        "local_nll": local_nll.detach(),
        "goal_nll": goal_nll.detach(),
        "local_mae": local_mae.detach(),
        "goal_mae": goal_mae.detach(),
        "intent_mae": (weighted_mae / total_weight).detach(),
    }
