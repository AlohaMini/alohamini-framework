import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.agents.tools import RobotTools
from alohamini.agents.types import CameraView
from alohamini.agents.vision import Vision
from alohamini.perception.measurement import measure_object
from alohamini.perception.projection import mask_points, triangulate


def scene(*, depth=True):
    intrinsics = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    top = np.eye(4)
    top[:3, :3] = np.diag([1, -1, -1])
    top[2, 3] = 1
    side = np.eye(4)
    side[:3, :3] = [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
    side[0, 3] = 1
    rgb = np.zeros((101, 101, 3), np.uint8)
    rgb[45:56, 40:61, 2] = 255
    wrist = np.zeros_like(rgb)
    wrist[46:55, 45:56, 2] = 255
    return {
        "head": CameraView(rgb, intrinsics, top, np.ones(rgb.shape[:2]) if depth else None),
        "left_wrist": CameraView(wrist, intrinsics, side),
    }


def test_tools_use_optical_z_and_expire_masks_after_motion():
    backend = SimpleNamespace(cameras=scene, state=dict, wait=lambda n: n)
    tools = RobotTools(backend, Vision(), "Measure the blue object")
    (mask,) = tools.dispatch("find", ["head", "blue block"], {})
    assert mask["center"] == [50, 50]
    assert mask["box"] == [40, 45, 60, 55]
    found = tools.dispatch("measure", [mask], {})
    for item in (found, found["masks"], mask):
        [(pixels, label)] = tools.vision.outlines("head", [item])
        assert label == "blue block" and pixels.sum() == 231
    assert found["center"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert found["size"] == pytest.approx([0.20, 0.10, 0.0])
    assert found["top"] == 0 and found["grip_yaw"] == 90
    spot = tools.dispatch("to_world", ["head", [80, 30]], {})
    assert spot["xyz"] == pytest.approx([0.3, 0.2, 0])
    assert spot["source"] == "depth"
    pixel = tools.dispatch("to_pixel", [spot["xyz"]], {})
    assert pixel == pytest.approx([80, 30])
    json.dumps(tools.calls, allow_nan=False)
    tools.dispatch("wait", [1], {})
    with pytest.raises(ValueError, match="Stale"):
        tools.dispatch("measure", [mask["id"]], {})
    assert tools.dispatch("find", [], {"at": [50, 50]})[0]["id"] != mask["id"]


def test_measure_excludes_support_plane_at_mask_boundary():
    views = scene()
    head = views["head"]
    head.depth[45:56, 40:61] = 0.9
    head.rgb[45:56, 61:66, 2] = 255
    vision = Vision()
    vision.set_views({"head": head})
    block = vision.measure("blue")
    assert block["center"] == pytest.approx([0, 0, 0.1], abs=1e-6)
    assert block["size"][:2] == pytest.approx([0.18, 0.09])


def test_projection_and_measurement_accept_image_masks_without_agent_metadata():
    view = scene()["head"]
    mask = np.where(view.rgb[..., 2] > 0, 2, 0).astype(np.uint8)
    view.K[0, 1] = 10
    view.depth[45, 40] = np.nan
    points = mask_points(view, mask)
    assert points.shape == (230, 3)
    assert points[0] == pytest.approx([-0.085, 0.05, 0])
    result = measure_object([(view, mask)])
    assert result["source"] == "depth" and result["top"] == 0
    with pytest.raises(ValueError, match="mask"):
        measure_object([(view, mask[:-1])])
    with pytest.raises(ValueError, match="two observations"):
        triangulate([(view, [50, 50])])


def test_two_rgb_views_and_explicit_plane():
    vision = Vision()
    vision.set_views(scene(depth=False))
    world = vision.to_world("head", [75, 25], z=0.2)
    assert world["source"] == "plane" and world["xyz"] == pytest.approx([0.2, 0.2, 0.2])
    other = vision.to_pixel(world["xyz"], "left_wrist")
    assert other == pytest.approx([75, 25])
    pair = vision.to_world("head", [75, 25], pair=["left_wrist", other])
    assert pair["xyz"] == pytest.approx(world["xyz"])
    assert pair["source"] == "triangulation"
    assert vision.to_pixel([0, 0, 2]) is None
    assert vision.to_pixel([1, 1, 0]) is None
    masks = [
        vision.find("head", points=[[50, 50], [1, 1]], labels=[1, 0])[0],
        vision.find("left_wrist", box=[44, 45, 56, 55])[0],
    ]
    found = vision.measure(masks)
    assert found["source"] == "silhouettes"
    assert found["center"] == pytest.approx([0, 0, 0], abs=0.01)
    assert found["size"] == pytest.approx([0.2, 0.1, 0.08], abs=0.02)
    assert vision.measure("蓝色方块")["size"] == found["size"]
    json.dumps(found, allow_nan=False)


def test_missing_calibration_invalid_depth_and_degenerate_rays():
    vision = Vision()
    views = scene()
    rgb = views["head"].rgb
    views["head"].depth.fill(np.nan)
    views.update(uncalibrated=CameraView(rgb), duplicate=views["head"])
    vision.set_views(views)
    with pytest.raises(ValueError, match="intrinsics"):
        vision.measure(vision.find("uncalibrated", at=[50, 50])[0])
    with pytest.raises(ValueError, match="depth"):
        vision.measure(("head", (50, 50)))
    with pytest.raises(ValueError, match="positive"):
        vision.to_world("head", [50, 50])
    with pytest.raises(ValueError, match="parallel"):
        vision.to_world("left_wrist", [50, 50], z=0.5)
    with pytest.raises(ValueError, match="distinct"):
        vision.to_world("head", [50, 50], pair=["duplicate", [50, 50]])
    with pytest.raises(ValueError, match="Inconsistent"):
        vision.to_world("head", [50, 50], pair=["left_wrist", [75, 50]])
    with pytest.raises(ValueError, match="in-frame"):
        vision.find(at=[-1, 50])
    with pytest.raises(ValueError, match="SAM3"):
        vision.find(text="mug")
    with pytest.raises(ValueError, match="0 or 1"):
        vision.find(points=[[1, 2]], labels=[3])


def test_sam3_receives_rgb_prompt_and_closes(monkeypatch):
    image = scene()["head"]
    calls = []

    class Client:
        def __init__(self, url):
            calls.append(url)

        def segment(self, rgb, **prompt):
            assert rgb is image.rgb
            calls.append(prompt["text"])
            return [SimpleNamespace(mask=rgb[:, :, 2] > 0, score=0.75)]

        def close(self):
            calls.append("closed")

    monkeypatch.setitem(
        sys.modules, "rua_harness.vision.sam3_client", SimpleNamespace(Sam3Client=Client)
    )
    vision = Vision("http://localhost:18300")
    vision.set_views({"head": image})
    item = vision.find(text="a mug")[0]
    assert item["score"] == 0.75
    assert vision.measure(item["id"])["views"] == ["head"]
    vision.close()
    assert calls == ["http://localhost:18300", "a mug", "closed"]


def test_estimates_are_explicit_per_frame_and_never_replace_sensor_depth():
    calls = []

    def infer(rgb, fx):
        calls.append(fx)
        return np.full(rgb.shape[:2], 0.75, np.float32)

    infer.source = "metric3d"
    views = scene()
    backend = SimpleNamespace(cameras=lambda: views, state=dict, wait=lambda n: n)
    tools = RobotTools(backend, Vision(estimator=infer), "Inspect")
    measured = tools.dispatch("measure", ["blue"], {"cams": "head"})
    assert measured["source"] == "depth" and measured["top"] == 0
    assert not calls
    found = tools.dispatch("estimate_3d", [], {"target": "blue"})
    assert found["estimated"] and found["source"] == "metric3d"
    assert found["top"] == pytest.approx(0.25)
    point = tools.dispatch("estimate_3d", [], {"xy": [50, 50]})
    assert point["xyz"] == pytest.approx([0, 0, 0.25])
    assert calls == [100]
    assert tools.dispatch("depth", [], {})[50, 50] == 1
    assert tools.dispatch("to_world", ["head", [50, 50]], {})["xyz"] == [0, 0, 0]
    tools.dispatch("wait", [1], {})
    views["head"] = scene(depth=False)["head"]
    with pytest.raises(ValueError, match="Stale"):
        tools.dispatch("estimate_3d", [], {"target": found["masks"]["head"]})
    assert tools.dispatch("estimate_3d", [], {"xy": [50, 50]})["estimated"]
    assert calls == [100, 100]
    with pytest.raises(ValueError, match="No measured depth"):
        tools.dispatch("depth", [], {})
    with pytest.raises(ValueError, match="requires valid depth"):
        tools.dispatch("measure", ["blue"], {"cams": "head"})
    assert tools.dispatch("things", [], {}) == [measured]
    assert views["head"].depth is None
    assert "estimate_3d" not in RobotTools(backend, Vision(), "demo").handlers
