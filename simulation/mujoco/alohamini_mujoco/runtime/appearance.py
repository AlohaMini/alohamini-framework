"""Robot materials and lighting for the native MuJoCo renderer."""

import xml.etree.ElementTree as ET

APPEARANCES = ("urdf", "studio")


def _both(*parts):
    return [f"{side}_{part}" for side in ("left", "right") for part in parts]


_ARMS = _both("Base", "Upper_Arm", "Lower_Arm", "wrist_yaw")
_SERVOS = _both("Rotation_Pitch", "Wrist_Pitch_Roll")
_CAMERAS = ["front_camera", "chest_camera", "back_camera", *_both("camera")]
_WHEELS = ["wheel1", "wheel2", "wheel3"]

# Name, RGB, specular, shininess, metallic, roughness, URDF links.
_PRO_FINISHES = (
    ("chassis_white", "0.91 0.92 0.90", "0.32", "0.28", "0.02", "0.34", ["base_cad_link"]),
    ("lift_white", "0.89 0.90 0.88", "0.32", "0.28", "0.02", "0.34", ["vertical_link"]),
    ("arm_black", "0.115 0.122 0.138", "0.48", "0.42", "0.08", "0.36", _ARMS),
    ("servo_obsidian", "0.072 0.078 0.090", "0.72", "0.68", "0.14", "0.18", _SERVOS),
    ("jaw_fixed", "0.105 0.112 0.126", "0.42", "0.35", "0.06", "0.42", _both("Fixed_Jaw")),
    ("jaw_moving", "0.185 0.195 0.215", "0.38", "0.32", "0.05", "0.46", _both("Moving_Jaw")),
    ("camera_gloss", "0.060 0.065 0.075", "0.82", "0.80", "0.22", "0.15", _CAMERAS),
    ("wheel_rubber", "0.095 0.098 0.105", "0.12", "0.10", "0.0", "0.86", _WHEELS),
)


def add_robot_appearance(model_id, appearance, visual, asset, world):
    """Add MJCF lighting and return material overrides for visual geometry by link."""
    if appearance == "urdf":
        ET.SubElement(visual, "headlight", ambient="0.4 0.4 0.4", diffuse="0.7 0.7 0.7")
        return {}
    if model_id != "alohamini2pro":
        raise ValueError("Studio appearance requires alohamini2pro")

    ET.SubElement(
        visual,
        "headlight",
        ambient="0.38 0.38 0.40",
        diffuse="0.72 0.72 0.70",
        specular="0.35 0.35 0.35",
    )
    ET.SubElement(
        world,
        "light",
        name="alohamini_key_light",
        directional="true",
        pos="0.65 -0.85 2.20",
        dir="-0.26 0.36 -0.89",
        diffuse="0.68 0.68 0.66",
        specular="0.32 0.32 0.32",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        name="alohamini_fill_light",
        directional="true",
        pos="-0.80 0.85 1.85",
        dir="0.38 -0.42 -0.82",
        diffuse="0.28 0.30 0.34",
        specular="0.10 0.10 0.10",
        castshadow="false",
    )
    materials = {}
    for name, rgb, specular, shininess, metallic, roughness, links in _PRO_FINISHES:
        material = f"alohamini_{name}"
        ET.SubElement(
            asset,
            "material",
            name=material,
            rgba=f"{rgb} 1",
            specular=specular,
            shininess=shininess,
            metallic=metallic,
            roughness=roughness,
        )
        materials.update(dict.fromkeys(links, material))
    return materials
