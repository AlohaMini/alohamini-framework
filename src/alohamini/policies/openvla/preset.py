"""Original OpenVLA fine-tuning recipe and recorded-coordinate adaptation."""

from copy import deepcopy

from alohamini.learning.processor import source_image_size


def apply_preset(settings):
    cfg = deepcopy(settings)
    for key, value in dict(
        state="none",
        batch_size=16,
        save_freq=5000,
        mixed_precision="bfloat16",
        trainable_dtype="float32",
        return_uint8=True,
        scheduler={"type": "none"},
        ema={"enable": False},
    ).items():
        cfg.setdefault(key, value)
    if "num_epochs" not in cfg:
        cfg.setdefault("steps", 200000)
    if "image_size" not in cfg and cfg.get("dataset"):
        cfg["image_size"] = source_image_size(cfg)
    cfg["paper_preset"] = {
        "name": (
            "openvla-7b-oxe-v1"
            if cfg.get("model", {}).get("openx_action_order")
            else "openvla-7b-recorded-v1"
        ),
        "repository": "https://github.com/openvla/openvla",
        "revision": "c8f03f48af692657d3060c19588038c7220e9af9",
        "time": "one frame and its current action at the selected dataset rate",
        "images": "one RGB, bicubic 224, DINOv2 and SigLIP normalization",
        "language": "lowercase Llama-2 In/Out prompt; action tokens and EOS supervised",
        "state": "no proprioception input to the network",
        "action": "current action in selected named fields and units",
        "paper_protocol": "OXE: delta XYZ (m), delta RPY (rad), absolute gripper [0,1]",
        "normalization": "training q01/q99, clipped to [-1,1]; OXE passes gripper through",
        "training": "AdamW 5e-4, batch 16, 200k updates; LoRA r32/alpha16",
        "adaptations": [
            "torchvision training crop and color jitter",
            "recorded: action-ID-only decoding; collapsed quantiles use observed range",
        ],
        "overrides": deepcopy(
            settings.get("paper_preset", {}).get(
                "overrides", {k: v for k, v in settings.items() if k != "paper_preset"}
            )
        ),
    }
    return cfg
