"""Framework-independent feature descriptions for local policies."""

from dataclasses import dataclass, field
from enum import Enum

MODEL_DTYPES = ("float32", "bfloat16")
ALL_MODEL_DTYPES = (*MODEL_DTYPES, "float16")


def validate_model_dtype(value, allowed=MODEL_DTYPES):
    if value not in allowed:
        raise ValueError(f"policy.dtype must be one of {', '.join(allowed)}")


def model_dtype_options(config_class, options, *, public=False, cli_keys=()):
    """Translate the public dtype to/from the field actually consumed by the model."""
    path = getattr(config_class, "model_dtype_field", "dtype")
    parent, _, key = path.rpartition(".")
    native = options.get(parent, {}) if parent else options
    if key not in native and "dtype" not in options:
        return options
    if path == "dtype" and not hasattr(config_class, "dtype"):
        name = getattr(config_class, "__name__", "This policy")
        raise ValueError(f"{name} does not support --policy.dtype")
    allowed = getattr(config_class, "model_dtypes", MODEL_DTYPES)
    if path == "dtype":
        validate_model_dtype(options["dtype"], allowed)
        return options
    value = options["dtype"] if "dtype" in options else native[key]
    if key in native and native[key] != value:
        public_cli = "policy.dtype" in cli_keys
        native_cli = f"policy.{parent or key}" in cli_keys
        if public_cli == native_cli:
            raise ValueError(f"Conflicting policy.dtype and {path}")
        if native_cli:
            value = native[key]
    validate_model_dtype(value, allowed)
    result = dict(options)
    if parent:
        native = dict(native)
        result[parent] = native
    else:
        native = result
    if public:
        native.pop(key, None)
        result["dtype"] = value
    else:
        result.pop("dtype", None)
        native[key] = value
    return result


class NormalizationMode(str, Enum):
    IDENTITY = "IDENTITY"
    MEAN_STD = "MEAN_STD"
    MIN_MAX = "MIN_MAX"
    QUANTILES = "QUANTILES"


@dataclass
class PolicyFeature:
    type: str
    shape: tuple[int, ...]

    def __post_init__(self):
        self.shape = tuple(self.shape)
        if self.type not in {"VISUAL", "STATE", "ENV", "ACTION"}:
            raise ValueError(f"Unknown feature type: {self.type}")
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("Feature dimensions must be positive integers")


@dataclass
class PolicyConfig:
    model_dtype_field = "dtype"
    model_dtypes = MODEL_DTYPES

    input_features: dict[str, PolicyFeature] = field(default_factory=dict)
    output_features: dict[str, PolicyFeature] = field(default_factory=dict)

    def __post_init__(self):
        if hasattr(self, self.model_dtype_field):
            validate_model_dtype(getattr(self, self.model_dtype_field), self.model_dtypes)
        for features in (self.input_features, self.output_features):
            for key, value in features.items():
                if isinstance(value, dict):
                    features[key] = PolicyFeature(**value)
        if hasattr(self, "normalization_mapping"):
            self.normalization_mapping = {
                key: NormalizationMode(mode) for key, mode in self.normalization_mapping.items()
            }
        action = self.output_features.get("action")
        if action is None or action.type != "ACTION" or len(action.shape) != 1:
            raise ValueError("Policy requires a one-dimensional action feature")
        if self.robot_state_feature is not None and (
            self.robot_state_feature.type != "STATE" or len(self.robot_state_feature.shape) != 1
        ):
            raise ValueError("observation.state must be a one-dimensional STATE feature")
        for feature in self.image_features.values():
            if len(feature.shape) != 3 or feature.shape[0] != 3:
                raise ValueError("Images must use CHW RGB features")

    @property
    def image_features(self):
        return {k: v for k, v in self.input_features.items() if v.type == "VISUAL"}

    @property
    def robot_state_feature(self):
        return self.input_features.get("observation.state")

    @property
    def env_state_feature(self):
        return self.input_features.get("observation.environment_state")

    @property
    def action_feature(self):
        return self.output_features["action"]
