"""Named physical action selection, independent of state inputs and model slots.

An adapter declares action_field_mode, or action_field_modes and select_action_field_mode
when the layout depends on the selected weights. Use compact for a resizable action head,
slots for a named semantic layout, and mask for fixed-width heads. Masked policies must
exclude inactive channels from their loss and its denominator, and from noisy inputs
where applicable. A linear action_input_projection can use the common input hook.
Reserve native for objectives that cannot separate coordinates, such as joint token streams.
"""

import logging
from dataclasses import dataclass

from alohamini.fixed import (
    VELOCITIES,
    dimensions,
    recorded_action_names,
    select_action_names,
    validate,
)
from alohamini.learning.fixed import action_summary
from alohamini.policies.configuration import PolicyFeature


def action_field_modes(component):
    """Require a declared action layout, including for algorithms with a native objective."""
    modes = getattr(component, "action_field_modes", None)
    if modes is None:
        modes = (getattr(component, "action_field_mode", None),)
    if not modes or not set(modes) <= {"compact", "mask", "slots", "native"}:
        raise ValueError(f"{type(component).__name__} must declare its action field mode")
    return modes


def additional_fixed_fields(source, selection):
    """Resolve explicit names once, keeping captured positions authoritative."""
    if selection is None:
        return ()
    if source.get("training_only") or not source.get("robot_metadata"):
        raise ValueError("--fixed-dimensions requires named platform robot metadata")
    if isinstance(selection, str):
        selection = [selection]
    if not isinstance(selection, (list, tuple)) or not all(isinstance(s, str) for s in selection):
        raise ValueError("Expected a list of named fixed dimensions")
    model = source["robot_metadata"]["robot_model"]
    recorded = validate(source.get("fixed_dimensions"), model)
    requested = dimensions([n.strip() for s in selection for n in s.split(",")], model)
    names = source["features"]["action"]["names"]
    if not set(requested) <= set(names):
        raise ValueError("Requested fixed dimensions are absent from recorded actions")
    return tuple(n for n in names if n in requested and n not in recorded)


@dataclass(frozen=True)
class ActionFields:
    names: tuple[str, ...]
    targets: dict[str, float]
    mode: str
    extra_fixed: tuple[str, ...] = ()
    selected: tuple[str, ...] | None = None

    @property
    def active(self):
        if self.selected is not None:
            return tuple(self.names.index(name) for name in self.selected)
        return tuple(i for i, name in enumerate(self.names) if name not in self.targets)

    @property
    def fixed(self):
        """Inactive model channels, including axes awaiting a deployment target."""
        active = set(self.active)
        return tuple(i for i in range(len(self.names)) if i not in active)

    @property
    def unbound(self):
        return tuple(self.names[i] for i in self.fixed if self.names[i] not in self.targets)

    @property
    def active_names(self):
        return tuple(self.names[i] for i in self.active)

    def project(self, recorded):
        """Select physical labels or fixed-width outputs in the supervised order."""
        if recorded.shape[-1] != len(self.names):
            raise ValueError("Physical action width differs from the recorded fields")
        return recorded[..., self.active]

    def assemble(self, predicted, targets):
        """Build a complete Host command only from predictions and bound targets."""
        if predicted.shape[-1] != len(self.active):
            raise ValueError("Physical prediction width differs from the selected actions")
        missing = [self.names[i] for i in self.fixed if self.names[i] not in targets]
        if missing:
            raise ValueError("Unbound action fields: " + ", ".join(missing))
        command = predicted.new_empty((*predicted.shape[:-1], len(self.names)))
        command[..., self.active] = predicted
        for name, value in targets.items():
            command[..., self.names.index(name)] = value
        return command

    @property
    def compact_stats(self):
        # Version 1 checkpoints keep full-width statistics even for compact heads.
        return self.mode == "compact" and self.selected is not None

    def compact_statistics(self, stats, transform):
        """Project coordinate-wise statistics; counts and time offsets have no action axis."""
        import numpy as np

        indices = self.model_indices(transform)
        action = {
            key: value if key in ("count", "offsets") else np.take(value, indices, axis=-1).tolist()
            for key, value in stats["action"].items()
        }
        return {**stats, "action": action}

    def statistics_names(self, names, transform):
        if self.compact_stats:
            return [names[i] for i in self.model_indices(transform)]
        return names

    def model_indices(self, transform):
        """Select whole pose blocks using the calibrated chain, with separate grippers."""
        if transform is None or transform.action in ("recorded", "joint_delta"):
            return self.active
        return self.pose_indices(transform.geometry)

    def pose_indices(self, geometry):
        if tuple(geometry.names) != self.names:
            raise ValueError("Kinematic fields differ from the recorded action order")
        indices = []
        active = set(self.active)
        for start, (_, chain, grip, _) in zip(geometry.arm_offsets, geometry.arms, strict=True):
            if active.intersection(chain):
                if self.selected is not None and not active.issuperset(chain):
                    raise ValueError("TCP action selection requires a complete arm joint chain")
                indices.extend(range(start, start + geometry.arm_pose_width))
            if grip in active:
                indices.append(start + geometry.arm_pose_width)
        tail = geometry.pose_width
        indices.extend(tail + j for j, i in enumerate(geometry.passthrough) if i in active)
        return tuple(indices)

    def manifest(self):
        return {
            "version": 2 if self.selected is not None else 1,
            "mode": self.mode,
            "recorded": list(self.names),
            "extra_fixed": list(self.extra_fixed),
            "active": list(self.active_names),
        }

    @classmethod
    def from_source(cls, source, mode, extra_fixed=(), summary=None, *, selected=None):
        available = recorded_action_names(source)
        names = tuple(source["features"]["action"]["names"])
        model = (source.get("robot_metadata") or {}).get("robot_model")
        targets = validate(source.get("fixed_dimensions"), model)
        if extra_fixed:
            if (
                not summary
                or summary.get("version") != 1
                or summary.get("names") != list(names)
                or len(summary.get("mean", ())) != len(names)
            ):
                raise ValueError("Extra fixed dimensions require training action means")
            for name in additional_fixed_fields(source, extra_fixed):
                targets[name] = 0.0 if name in VELOCITIES else summary["mean"][names.index(name)]
            targets = validate({"version": 1, "targets": targets}, model)
        if selected is not None:
            ordered = tuple(n for n in available if n in selected and n not in targets)
            if not selected or ordered != selected:
                raise ValueError("Select active recorded actions in recorded order")
            if mode == "native" and selected != names:
                raise ValueError("This native policy objective requires all action fields")
        elif not targets:
            raise ValueError("Fixed action fields require unique, matching recorded names")
        if len(targets) == len(names):
            raise ValueError("Training requires at least one non-fixed action field")
        return cls(names, targets, mode, tuple(extra_fixed), selected)

    @classmethod
    def restore(cls, manifest, component):
        saved = manifest.get("action_fields")
        if saved is None:
            return None  # Checkpoints predating field selection always used their original head.
        modes = action_field_modes(component)
        if not isinstance(saved, dict) or saved.get("mode") not in ("native", *modes):
            raise ValueError("Unsupported checkpoint action field mode")
        extra = saved.get("extra_fixed", [])
        if not isinstance(extra, list) or (
            extra and list(additional_fixed_fields(manifest["source_info"], extra)) != extra
        ):
            raise ValueError("Invalid extra fixed action fields in checkpoint")
        selected = None
        if saved.get("version") == 2:
            if not isinstance(saved.get("active"), list):
                raise ValueError("Invalid selected action fields in checkpoint")
            selected = tuple(saved["active"])
        fields = cls.from_source(
            manifest["source_info"],
            saved["mode"],
            extra,
            manifest.get("physical_action_summary"),
            selected=selected,
        )
        if fields.manifest() != saved:
            raise ValueError("Checkpoint action fields differ from the recorded names or order")
        return fields


def configure_action_fields(samples, component, options, settings, *, checkpoint=None):
    """Resolve once for both training and statistics. Never infer fixed axes from variance."""
    options.update(input_features=samples.input_features, output_features=samples.output_features)
    extra = getattr(samples, "extra_fixed", ())
    source = samples.info
    previous = ActionFields.restore(checkpoint, component) if checkpoint is not None else None
    selected = select_action_names(
        settings.get("action"),
        source.get("features", {}).get("action", {}).get("names"),
        robot_model=(source.get("robot_metadata") or {}).get("robot_model"),
    )
    if selected is not None and settings.get("fixed_dimensions") is not None:
        raise ValueError("Choose either --action or --fixed-dimensions")
    declared = "action_fields" in source
    summary = action_summary(getattr(samples, "source", samples)) if extra else None
    fields = None
    if checkpoint is not None:
        if previous:
            if selected is not None and selected != previous.active_names:
                raise ValueError("Training action fields differ from checkpoint")
            fields = ActionFields.from_source(
                source, previous.mode, extra, summary, selected=previous.selected
            )
            if fields.manifest() != previous.manifest() or (
                settings.get("resume") and fields.targets != previous.targets
            ):
                raise ValueError("Training action fields differ from checkpoint")
        elif extra or selected is not None:
            raise ValueError("Legacy checkpoints cannot change their training action fields")
    elif (
        selected is not None
        or declared
        or ((extra or source.get("fixed_dimensions")) and not source.get("training_only"))
    ):
        modes = action_field_modes(component)
        mode = modes[0]
        if selector := getattr(component, "select_action_field_mode", None):
            mode = selector(options)
            if mode not in ("native", *modes):
                raise ValueError(f"Undeclared action field mode: {mode}")
        elif mode == "compact" and settings.get("pretrained_path"):
            # External heads must retain the order used to initialize their weights.
            mode = "native"
        if selected is None and (declared or mode != "native"):
            selected = tuple(n for n in recorded_action_names(source) if n not in extra)
        fields = ActionFields.from_source(source, mode, extra, summary, selected=selected)
    samples.action_fields = fields
    if fields is None:
        return
    if fields.mode == "native" and fields.fixed:
        logging.getLogger(__name__).warning(
            "Fixed fields may contribute to the native action loss. Physical evaluation excludes "
            "them and deployment restores their targets."
        )
    transform = getattr(samples, "field_transform", None)
    if transform is not None and transform.action in ("tcp_absolute", "tcp_delta"):
        fields.model_indices(transform)
        joint_indices = {i for _, chain, _, _ in transform.geometry.arms for i in chain}
        if joint_indices.intersection(fields.fixed):
            logging.getLogger(__name__).warning(
                "TCP tracking requires movable arm joints. Deploy joint actions for fixed joints."
            )
    if fields.mode == "compact":
        width = len(fields.model_indices(transform))
        options["output_features"] = {
            **samples.output_features,
            "action": PolicyFeature("ACTION", (width,)),
        }
    logging.getLogger(__name__).info(
        "Action fields: %s, %d/%d active: %s",
        fields.mode,
        len(fields.active),
        len(fields.names),
        ", ".join(fields.manifest()["active"]),
    )


def bind_masked_actions(component, model, processor, fields, transform):
    """Resolve physical fields into the model's coordinate order before binding its loss."""
    active = fields.model_indices(transform)
    width = model.config.action_feature.shape[0]
    if not active or max(active) >= width:
        raise ValueError("Action fields are outside the configured model representation")
    fixed = tuple(i for i in range(width) if i not in active)
    model.config.active_action_indices = active
    model.config.fixed_action_indices = fixed
    if projection := getattr(component, "action_input_projection", None):
        mask_flow_inputs(model.get_submodule(projection), fixed)
    if bind := getattr(component, "bind_action_fields", None):
        bind(model, processor, fields)


def active_action_values(values, config):
    """Select supervised channels before reduction. Preserve legacy and padding conventions."""
    active = getattr(config, "active_action_indices", None)
    return values if active is None else values[..., active]


def zero_fixed_actions(values, config):
    """Exclude inactive coordinates from noisy inputs without modifying the caller's tensor."""
    if fixed := getattr(config, "fixed_action_indices", ()):
        values = values.clone()
        values[..., fixed] = 0
    return values


class CompactActionProcessor:
    """Present only the selected coordinates to the policy, including action history."""

    def __init__(self, processor, fields, transform=None):
        self.processor = processor
        self.indices = fields.model_indices(transform)

    def __getattr__(self, key):
        processor = self.__dict__.get("processor")
        if processor is None:
            raise AttributeError(key)
        return getattr(processor, key)

    def __call__(self, batch):
        selected = dict(batch)
        for key in ("action", "past_action"):
            if key in selected:
                selected[key] = selected[key][..., self.indices]
        return self.processor(selected)


def physical_prediction(values, config, fields):
    """Return the supervised physical channels, independent of the policy's internal width."""
    from alohamini.learning.processor import scale_action

    values = scale_action(
        values,
        getattr(config, "inference_action_scale_dims", ()),
        getattr(config, "inference_action_scale", 1.0),
    )
    if fields is not None:
        if fields.mode != "compact":
            values = fields.project(values)
        if values.shape[-1] != len(fields.active):
            raise ValueError("Decoded action width differs from the selected actions")
    return values


def _mask_projected_input(layer, inputs):
    # The same projection consumes noisy training samples and iterative denoising states.
    (values,) = inputs
    values = values.clone()
    values[..., layer.fixed_action_indices] = 0
    return (values,)


def mask_flow_inputs(projection, fixed_indices):
    """Keep checkpoint parameter keys intact and ignore noise in fixed slots."""
    fixed = tuple(fixed_indices)
    if not fixed:
        return
    if min(fixed) < 0 or max(fixed) >= projection.in_features:
        raise ValueError("Fixed action slot outside the policy input projection")
    if not hasattr(projection, "fixed_action_indices"):
        projection.register_forward_pre_hook(_mask_projected_input)
    projection.fixed_action_indices = fixed
