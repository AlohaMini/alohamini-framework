"""Jaw pressure shared by the interactive backend and scripted handover scoring."""

_ARMS = ("left", "right")


class JawContacts:
    """Require opposing pressure on both jaws across successive control ticks."""

    def __init__(self, world):
        from embodichain.lab.sim.sensors.contact import (
            ArticulationContactFilterCfg,
            ContactSensorCfg,
        )

        links = [f"{arm}_{part}_Jaw" for arm in _ARMS for part in ("Fixed", "Moving")]
        robot = world.robot.uid
        self.sensor = world.sim.add_sensor(
            ContactSensorCfg(
                uid="jaw_contacts",
                articulation_cfg_list=[
                    ArticulationContactFilterCfg(articulation_uid=robot, link_name_list=links)
                ],
                filter_need_both_actor=False,
            )
        )
        ids = self.sensor.get_actor_ids(robot, links)[0].tolist()
        self.pads = dict(zip(_ARMS, zip(ids[::2], ids[1::2], strict=True), strict=True))
        self.ticks = dict.fromkeys(_ARMS, 0)
        self.held_ids = {arm: set() for arm in _ARMS}
        self._durations = {arm: {} for arm in _ARMS}

    def update(self, world):
        self.sensor.update()
        data = self.sensor.get_data()
        valid = data["is_valid"] & data["impulse_valid"] & (data["impulse"] > 0)
        contacts = data["user_ids"][valid].tolist()
        normals = data["normal"][valid].cpu().numpy()
        for arm, (fixed, moving) in self.pads.items():
            fixed_on, moving_on = set(), set()
            if contacts:
                # Contact normals point from the first body to the second.
                inward = normals @ world.link_pose(f"{arm}_tcp")[:3, 1]
                for (a, b), dot in zip(contacts, inward, strict=True):
                    if a in (fixed, moving) and b in (fixed, moving):
                        continue
                    if (a == fixed and dot > 0.5) or (b == fixed and dot < -0.5):
                        fixed_on.add(b if a == fixed else a)
                    if (a == moving and dot < -0.5) or (b == moving and dot > 0.5):
                        moving_on.add(b if a == moving else a)
            self.held_ids[arm] = fixed_on & moving_on
            # Switching objects must restart the count, even if contacts overlap for a tick.
            previous = self._durations[arm]
            self._durations[arm] = {uid: previous.get(uid, 0) + 1 for uid in self.held_ids[arm]}
            self.ticks[arm] = max(self._durations[arm].values(), default=0)
