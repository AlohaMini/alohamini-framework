"""One local follower. No base, lift, network, camera or second arm is opened."""

import time

from alohamini.calibration.single_arm import load_arm_calibration
from alohamini.hardware.arm_binding import ArmBinding
from alohamini.hardware.feetech_device import FeetechBusDevice, PositionMotionProfile, StsInspection
from alohamini.runtime.arm_control import ArmController
from alohamini.runtime.host import NativeHost, _fault_message
from alohamini.runtime.lifecycle import CommandSubmission, HostPhase, HostSupervisor
from alohamini.runtime.startup import arm_coordinates
from alohamini.schema import CommandIdentity


def run_single_arm(binding: ArmBinding, poll):
    """Call a nonblocking local input poller with fresh joint angles in radians.

    Return partial physical targets, None to keep supervising or raise StopIteration
    to release. Coordinates are post-offset encoder angles, not URDF angles.
    """
    binding.require_control()
    values = load_arm_calibration(binding)
    motors = binding.motors
    joints, units, positions = arm_coordinates(motors, values)
    port = binding.port
    # Reject a different or already active arm before taking over a Host lifecycle.
    with StsInspection(port, binding.addresses) as reader:
        binding.verify(reader)
        reader.read_calibration()
    device = FeetechBusDevice(
        port,
        motors,
        position_calibrations=positions,
        position_units=units,
        position_profiles={m.name: PositionMotionProfile(300, 20) for m in motors},
        velocity_limits={},
    )
    devices = {"arm": device}
    control = ArmController(devices, joints)
    supervisor = HostSupervisor(devices, motors, control=control)
    sequence = 0
    finished = False

    def next_command():
        nonlocal sequence, finished
        try:
            targets = poll(control.measured_positions)
        except StopIteration:
            finished = True
            control.clear_targets()
            return None
        if targets is None:
            return None
        sequence += 1
        status = supervisor.status
        identity = CommandIdentity(
            "local_arm", sequence, status.host_session_id, status.control_epoch
        )
        return CommandSubmission(identity, lambda: control.set_targets(targets))

    enabled = False
    try:
        supervisor.start()
        device.prepare_local_arm(values)
        preflight = supervisor.cycle()
        if preflight.status.phase is not HostPhase.READY:
            raise RuntimeError(_fault_message(preflight.status))
        for name, angle in control.measured_positions.items():
            positions[name].validate_position(angle)
        device.initialize_output_limits(control.initial_output_limits)
        device.enable_torque()
        enabled = True
        while not finished:
            started = time.monotonic()
            result = supervisor.cycle(poll_command=next_command)
            if result.status.phase is HostPhase.FAULT:
                raise RuntimeError(_fault_message(result.status))
            if not finished:
                time.sleep(max(0.0, NativeHost.PERIOD_S - (time.monotonic() - started)))
    finally:
        status = supervisor.close(hold_positions=enabled)
        if status.cleanup_failures:
            raise RuntimeError(f"Arm shutdown failed: {status.cleanup_failures}")
