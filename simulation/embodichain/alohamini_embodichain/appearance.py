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


# Calibrated PBR finishes tuned for the BlackStudioBooth four-softbox rig + ACES
# tone mapping. Clearcoat and specular strength are attached for OfflineRT.
_STUDIO_FINISHES = (
    (
        "chassis_white",
        (0.84, 0.85, 0.82),
        0.01,
        0.40,
        1.48,
        {"clearcoat": 0.06, "clearcoat_roughness": 0.28, "specular_strength": 0.48},
        ["base_cad_link"],
    ),
    (
        "lift_white",
        (0.82, 0.83, 0.80),
        0.01,
        0.42,
        1.48,
        {"clearcoat": 0.05, "clearcoat_roughness": 0.30, "specular_strength": 0.46},
        ["vertical_link"],
    ),
    (
        "arm_black",
        (0.24, 0.255, 0.285),
        0.14,
        0.40,
        1.52,
        {"clearcoat": 0.04, "clearcoat_roughness": 0.28, "specular_strength": 0.58},
        _both("Base", "Upper_Arm", "Lower_Arm", "wrist_yaw"),
    ),
    (
        "servo_obsidian",
        (0.18, 0.195, 0.225),
        0.26,
        0.26,
        1.55,
        {"clearcoat": 0.16, "clearcoat_roughness": 0.18, "specular_strength": 0.65},
        _both("Rotation_Pitch", "Wrist_Pitch_Roll"),
    ),
    (
        "jaw_fixed",
        (0.22, 0.235, 0.265),
        0.12,
        0.38,
        1.50,
        {"clearcoat": 0.06, "clearcoat_roughness": 0.26, "specular_strength": 0.55},
        _both("Fixed_Jaw"),
    ),
    (
        "jaw_moving",
        (0.27, 0.285, 0.315),
        0.10,
        0.40,
        1.50,
        {"clearcoat": 0.05, "clearcoat_roughness": 0.26, "specular_strength": 0.54},
        _both("Moving_Jaw"),
    ),
    (
        "camera_gloss",
        (0.15, 0.165, 0.195),
        0.32,
        0.16,
        1.55,
        {"clearcoat": 0.30, "clearcoat_roughness": 0.12, "specular_strength": 0.72},
        ["front_camera", "back_camera", "chest_camera", *_both("camera")],
    ),
    (
        "wheel_rubber",
        (0.16, 0.17, 0.19),
        0.0,
        0.86,
        1.48,
        {"specular_strength": 0.20},
        ["wheel1", "wheel2", "wheel3"],
    ),
)


def apply_robot_finishes(sim, robot, *, studio=False, is_rt=False):
    finishes = (
        _STUDIO_FINISHES
        if studio
        else (
            (name, color, metal, rough, 1.5, {}, links)
            for name, color, metal, rough, links in _FINISHES
        )
    )
    for name, color, metallic, roughness, ior, rt_params, links in finishes:
        material = sim.create_visual_material(
            VisualMaterialCfg(
                uid=f"alohamini_{name}",
                base_color=[*color, 1.0],
                metallic=metallic,
                roughness=roughness,
                ior=ior,
                parameters=dict(rt_params) if is_rt else {},
            )
        )
        robot.set_visual_material(material, link_names=links, shared=True, update_default=True)


def pla_material(
    uid,
    color,
    *,
    roughness=0.29,
    is_rt,
    clearcoat=0.16,
    clearcoat_roughness=0.20,
    specular=0.52,
    transmission=0.0,
    transmission_color=None,
):
    params = {}
    if is_rt:
        params = {
            "clearcoat": clearcoat,
            "clearcoat_roughness": clearcoat_roughness,
            "specular_strength": specular,
        }
        if transmission > 0.0 and transmission_color is not None:
            params["diffuse_transmission_strength"] = transmission
            params["diffuse_transmission_color"] = list(transmission_color)
    return VisualMaterialCfg(
        uid=uid,
        base_color=[*color, 1.0],
        metallic=0.0,
        roughness=roughness,
        ior=1.46,
        parameters=params,
    )
