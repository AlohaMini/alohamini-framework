"""AlohaMini 2 Pro finishes for the native renderer."""

from embodichain.lab.sim.material import VisualMaterialCfg


def _both(*parts):
    return [f"{side}_{part}" for side in ("left", "right") for part in parts]


# The chassis and shoulder brackets are light; both arm assemblies have the
# same finish. The source visuals generally contain one mesh per whole link.
_FINISHES = (
    ("shell", (0.84, 0.83, 0.79), 0.07, 0.45, ["base_cad_link", *_both("Base")]),
    ("lift", (0.73, 0.73, 0.71), 0.32, 0.43, ["vertical_link"]),
    ("arms", (0.14, 0.144, 0.152), 0.26, 0.39, _both("Upper_Arm", "Lower_Arm")),
    ("joints", (0.171, 0.175, 0.183), 0.38, 0.36, _both("Rotation_Pitch", "Wrist_Pitch_Roll")),
    ("grippers", (0.142, 0.146, 0.151), 0.20, 0.45, _both("wrist_yaw", "Fixed_Jaw", "Moving_Jaw")),
    ("wheels", (0.047, 0.049, 0.053), 0.0, 0.82, ["wheel1", "wheel2", "wheel3"]),
    (
        "cameras",
        (0.045, 0.049, 0.055),
        0.06,
        0.40,
        ["front_camera", "back_camera", "chest_camera", *_both("camera")],
    ),
)


def apply_robot_finishes(sim, robot):
    for name, color, metallic, roughness, links in _FINISHES:
        material = sim.create_visual_material(
            VisualMaterialCfg(
                uid=f"alohamini_{name}",
                base_color=[*color, 1.0],
                metallic=metallic,
                roughness=roughness,
            )
        )
        robot.set_visual_material(material, link_names=links, shared=True, update_default=True)
