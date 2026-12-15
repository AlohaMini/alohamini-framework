"""Fit mobile-base speed classes and weights from unique training actions."""

import logging
import math
from itertools import combinations, islice

import torch

from alohamini.inputs.keyboard import BASE_SPEED_LEVELS
from alohamini.learning.data_index import ordered_indices

BASE_SPEEDS = {
    "x.vel": tuple(xy for xy, _ in BASE_SPEED_LEVELS),
    "y.vel": tuple(xy for xy, _ in BASE_SPEED_LEVELS),
    "theta.vel": tuple(float(yaw) for _, yaw in BASE_SPEED_LEVELS),
}


def nearest_class(values, centers):
    """Nearest center; ties choose the first configured class, as in legacy AM-ACT."""
    centers = torch.as_tensor(centers, device=values.device, dtype=values.dtype)
    return (values.unsqueeze(-1) - centers).abs().argmin(-1)


def _centers(speeds):
    return [-v for v in reversed(speeds)] + [0.0, *speeds]


# Keep the first-level head for axes without any recognizable motion.
BASE_CLASSES = {name: _centers(speeds[:1]) for name, speeds in BASE_SPEEDS.items()}


class _BaseCounts:
    """One pass over the actions, even if a new speed first appears in the last block."""

    def __init__(self, name):
        self.name = name
        self.speeds = BASE_SPEEDS[name]
        self.grid = torch.tensor(_centers(self.speeds), dtype=torch.float32)
        self.hits = torch.zeros(len(self.grid), dtype=torch.int64)
        self.other = {}

    def add(self, values):
        if not torch.isfinite(values).all():
            raise ValueError(f"AM-ACT {self.name} training targets must be finite")
        # A keyboard block normally contains at most seven distinct values.
        values, frequencies = torch.unique(values, return_counts=True)
        labels = nearest_class(values, self.grid)
        matched = torch.isclose(values, self.grid[labels], rtol=1e-6, atol=1e-7)
        self.hits.scatter_add_(0, labels[matched], frequencies[matched])
        if matched.all():
            return
        # Off-grid targets never introduce classes. Count them for the seven possible
        # speed subsets so the final labels match the processor without storing rows.
        other, weights = values[~matched], frequencies[~matched]
        for size in range(1, len(self.speeds) + 1):
            for subset in combinations(self.speeds, size):
                centers = _centers(subset)
                if subset not in self.other:
                    self.other[subset] = torch.zeros(len(centers), dtype=torch.int64)
                self.other[subset].scatter_add_(0, nearest_class(other, centers), weights)

    def resolve(self):
        hits = dict(zip(_centers(self.speeds), self.hits.tolist(), strict=True))
        speeds = tuple(v for v in self.speeds if hits[v] or hits[-v])
        centers = _centers(speeds) if speeds else BASE_CLASSES[self.name].copy()
        counts = torch.tensor([hits[v] for v in centers], dtype=torch.int64)
        if self.other:
            extra = self.other[speeds or self.speeds[:1]]
            counts += extra
            logging.warning(
                "AM-ACT %s: %d off-grid targets assigned to nearest class in %s",
                self.name,
                int(extra.sum()),
                centers,
            )
        return centers, counts


def class_weights(counts, strategy="sqrt_inverse_frequency", max_ratio=5.0, reference_index=None):
    if strategy not in {"none", "inverse_frequency", "sqrt_inverse_frequency"}:
        raise ValueError("Unknown class weighting strategy")
    if not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("Class weight ratio must be finite and >= 1")
    count = torch.as_tensor(counts, dtype=torch.float64)
    if not torch.isfinite(count).all() or (count < 0).any() or count.sum() <= 0:
        raise ValueError("Class counts must be nonnegative with at least one observed frame")
    if strategy == "none":
        return torch.ones_like(count).tolist()
    exponent = 0.5 if strategy == "sqrt_inverse_frequency" else 1.0
    # An absent class receives the cap, never an infinite weight. It still has
    # no positive examples; weighting cannot teach a missing motion direction.
    reference_index = int(count.argmax()) if reference_index is None else reference_index
    reference = count[reference_index].clamp_min(1)
    weights = (reference / count.clamp_min(1)).pow(exponent).clamp(min=1, max=max_ratio)
    weights[count == 0] = max_ratio
    weights[reference_index] = 1
    return weights.tolist()


def prepare_options(options, samples):
    """Resolve coordinates and fit counts without decoding images or counting padding."""
    names = samples.info["features"]["action"]["names"]
    auto = options.get("base_classification", True) and not options.get("discrete_action_dims")
    if auto:
        missing = set(BASE_CLASSES) - set(names)
        if missing:
            raise ValueError(
                f"Base classification needs named Host coordinates {sorted(missing)}; "
                "set base_classification=false for other datasets"
            )
        options["discrete_action_dims"] = [
            names.index(name)
            for name in BASE_SPEEDS
            if names.index(name) not in options.get("fixed_action_dims", ())
        ]
        if not options["discrete_action_dims"]:
            options["base_classification"] = False
            options["discrete_action_values"] = []
    dims = options.get("discrete_action_dims", [])
    if not dims:
        return
    centers = options.get("discrete_action_values", [])
    if (not auto and len(dims) != len(centers)) or any(not 0 <= d < len(names) for d in dims):
        raise ValueError("Discrete coordinates and centers do not match the action contract")
    # This is the same selected physical population as AlohaMiniDataset.statistics.
    # Boundary padding only repeats rows already in this set; no padded copies
    # or overlapping action chunks increase a frame's frequency.
    rows = iter(ordered_indices(samples._used_rows["action"]))
    profiles = [_BaseCounts(names[dim]) for dim in dims] if auto else []
    counts = [torch.zeros(len(values), dtype=torch.int64) for values in centers]
    while indices := list(islice(rows, 8192)):
        actions = torch.tensor([samples.rows[i]["action"] for i in indices], dtype=torch.float32)
        if auto:
            for dim, profile in zip(dims, profiles, strict=True):
                profile.add(actions[:, dim])
            continue
        for i, (dim, values) in enumerate(zip(dims, centers, strict=True)):
            counts[i] += torch.bincount(
                nearest_class(actions[:, dim], values), minlength=len(values)
            )
    if auto:
        resolved = [profile.resolve() for profile in profiles]
        centers = options["discrete_action_values"] = [values for values, _ in resolved]
        counts = [count for _, count in resolved]
    options["discrete_action_class_counts"] = [count.tolist() for count in counts]
    if options.get("discrete_action_mask_absent_classes", False):
        options["discrete_action_active_classes"] = [(count > 0).tolist() for count in counts]
    manual = (
        options.get("discrete_action_class_weights")
        and options.get("discrete_action_weight_source") != "training_frames"
    )
    if not manual:
        options["discrete_action_class_weights"] = [
            class_weights(
                count,
                options.get("discrete_action_weighting", "sqrt_inverse_frequency"),
                options.get("discrete_action_max_weight_ratio", 5.0),
                values.index(0.0) if 0.0 in values else None,
            )
            for count, values in zip(counts, centers, strict=True)
        ]
    options["discrete_action_weight_source"] = "manual" if manual else "training_frames"
    for dim, count in zip(dims, counts, strict=True):
        if (count == 0).any():
            logging.warning(
                "AM-ACT %s class counts %s: absent classes have no positive supervision",
                names[dim],
                count.tolist(),
            )
    logging.info(
        "AM-ACT classes=%s frame counts=%s weights=%s",
        {names[d]: values for d, values in zip(dims, centers, strict=True)},
        options["discrete_action_class_counts"],
        options["discrete_action_class_weights"],
    )
    if options.get("discrete_action_mask_absent_classes", False):
        logging.info("AM-ACT active classes=%s", options["discrete_action_active_classes"])


def classification_metrics(logits, labels, valid, dim):
    predicted = logits.argmax(-1)
    classes = logits.shape[-1]
    matrix = torch.bincount(
        (labels[valid] * classes + predicted[valid]), minlength=classes * classes
    ).reshape(classes, classes)
    outputs = {}
    for actual in range(classes):
        prefix = f"classification_dim_{dim}_class_{actual}"
        support = matrix[actual].sum()
        outputs[f"{prefix}_support"] = support
        outputs[f"{prefix}_recall"] = matrix[actual, actual] / support.clamp_min(1)
        for prediction in range(classes):
            outputs[f"classification_confusion_dim_{dim}_{actual}_{prediction}"] = matrix[
                actual, prediction
            ]
    return outputs
