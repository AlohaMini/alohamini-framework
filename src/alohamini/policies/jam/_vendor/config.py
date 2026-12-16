import math
from collections.abc import Mapping

def validate_transition_loss(config):
    """Require the only supported training objective and return its time unit."""
    if config is None:
        raise ValueError("transition_loss must explicitly select velocity; endpoint configurations are unsupported")
    if not isinstance(config, Mapping):
        raise ValueError("transition_loss must be a velocity mapping")
    unknown = set(config) - {"type", "reference_dt"}
    if unknown:
        raise ValueError(f"unsupported transition_loss fields: {sorted(unknown)}")
    if config.get("type") != "velocity":
        raise ValueError("transition_loss.type must be velocity")
    reference_dt = config.get("reference_dt", 0.1)
    try:
        valid_reference = (not isinstance(reference_dt, bool)
                           and math.isfinite(float(reference_dt))
                           and float(reference_dt) > 0)
    except (TypeError, ValueError):
        valid_reference = False
    if not valid_reference:
        raise ValueError("transition_loss.reference_dt must be finite and positive")
    return float(reference_dt)
