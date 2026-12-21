"""Opt-in control settings measured on the AlohaMini2Pro right arm."""

from alohamini.hardware.feetech_device import PositionPID

TUNED_RIGHT_PID = {
    "arm_right_shoulder_lift": PositionPID(p=20, i=1, d=32, integral_limit=8),
    "arm_right_elbow_flex": PositionPID(p=20, i=1, d=40, integral_limit=8),
}

# Inverse stiffness measured with P=16, in model radians per N m.
_GRAVITY_GAIN = {
    "right_shoulder_lift": 0.014048077986747438,
    "right_elbow_flex": 0.01604697688727017,
}


def right_arm_feedforward(model, reference, encoders, pid):
    """Bind static empty-arm gravity compensation to calibrated Host angles."""
    if reference is None or reference.get("role") != "robot":
        raise ValueError("Right-arm gravity requires an installed robot Home reference profile")
    from alohamini.model.joint_spec import ModelJointSpecification
    from alohamini.simulation.actuators import gravity_position_targets
    from alohamini.simulation.description import Description
    from alohamini.simulation.gravity import GravityModel

    specification = ModelJointSpecification.from_model(model)
    description = Description(model, inertial_only=True)
    gravity = GravityModel(description, joint_names=_GRAVITY_GAIN)
    right_mapping = reference["arms"]["right"]["joints"]
    bindings = {}
    for name in gravity.required_positions - {"vertical_move"}:
        motor = specification.joints[name].host_field.removesuffix(".pos")
        entry = right_mapping[motor.removeprefix("arm_right_")]
        encoder = encoders[motor]
        # The model and Host use the same post-offset ticks with different
        # angle zeroes and directions. This affine map preserves fractional ticks.
        scale = entry["sign"] * entry["joint_per_encoder_ratio"] / (
            encoder.direction * encoder.joint_per_encoder_ratio
        )
        encoder_reference = encoder.position_from_tick(entry["reference_tick"])
        zero = entry["reference_q_rad"] - scale * encoder_reference
        bindings[name] = motor, scale, zero
    compensated = {name: bindings[name][0] for name in _GRAVITY_GAIN}
    gains = dict(_GRAVITY_GAIN)
    for name, motor in compensated.items():
        if motor in pid:
            gains[name] *= 16 / pid[motor].p

    def apply(goals, measured):
        selected = [name for name, motor in compensated.items() if motor in goals]
        if not selected:
            return {}
        # Level base: lift translates the entire arm along Z, leaving the
        # shoulder and elbow moment arms and the gravity vector unchanged.
        pose = {"vertical_move": 0.0}
        pose.update({
            name: scale * goals.get(motor, measured[motor]) + zero
            for name, (motor, scale, zero) in bindings.items()
        })
        loads = gravity.loads(pose)
        corrections = {}
        for name in selected:
            motor, scale, zero = bindings[name]
            joint = description.joints[name]
            lower, upper = specification.joints[name].command_limits
            load = max(-joint.effort, min(joint.effort, loads[name]))
            corrected = gravity_position_targets(
                pose[name], load, None, lower, upper, calibrated_gain=gains[name]
            )
            corrections[motor] = (float(corrected) - zero) / scale
        return corrections

    return apply
