"""供 Agent 读取训练算法和启动前的检查结果。"""

from alohamini.policies.registry import ALGORITHMS, algorithm


_LABELS = {
    "act": "ACT",
    "am_act": "AM-ACT",
    "pi05": "π0.5",
    "pi0": "π0",
    "pi0_fast": "π0-FAST",
    "smolvla": "SmolVLA",
    "diffusion": "Diffusion Policy",
}
def training_catalog():
    return [
        {"id": name, "label": _LABELS.get(name, name.replace("_", " ").upper())}
        for name in sorted(ALGORITHMS, key=lambda name: (name != "act", name))
    ]


def inspect_training(policy, device, pretrained_path, assets):
    from alohamini.learning.checkpoint import _asset_fields
    from alohamini.learning.execution import validate_local_workers
    from alohamini.learning.resources import check_training_resources

    fields = _asset_fields(algorithm(policy))
    issues = []
    try:
        validate_local_workers(1, device)
    except (ValueError, RuntimeError) as error:
        issues.append({"code": "device", "detail": str(error)})

    report = check_training_resources({
        "policy": policy,
        "device": device,
        "pretrained_path": pretrained_path,
        "model": {name: assets[name] for name in fields if name in assets},
    })
    for error in report["errors"]:
        detail = error["message"]
        stage = error["stage"]
        code = "options"
        if detail == "--policy.path requires an AlohaMini checkpoint model directory":
            code = "native_checkpoint"
        elif stage in ("checkpoint", "weights"):
            code = "weights"
        elif not pretrained_path and "--policy.path" in detail:
            code = "missing_weights"
        issues.append({"code": code, "detail": detail})

    for resource in report["resources"]:
        missing = not resource["requested_path"]
        if resource["status"] != "failed" and not (
            resource["status"] == "blocked" and missing and resource["depends_on"]
        ):
            continue
        if resource["kind"] == "weights":
            code = "weights"
        elif resource["kind"] in ("tokenizer", "processor"):
            code = resource["name"].removesuffix("_path")
        else:
            code = "options"
        if missing and code != "options":
            code = f"missing_{code}"
        detail = resource["error"]["message"] if resource["error"] else resource["reason"]
        issues.append({"code": code, "detail": detail})
    return {"assets": list(fields), "issues": issues}
