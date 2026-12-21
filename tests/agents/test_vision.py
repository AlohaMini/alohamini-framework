import json
from contextlib import nullcontext
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from alohamini.agents.cells import NotFound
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
    backend = SimpleNamespace(cameras=scene, state=dict, wait=lambda n: n, describe=lambda: "robot")
    tools = RobotTools(backend, Vision(), "Measure the blue object")
    (mask,) = tools.dispatch("find", ["head", "blue block"], {})
    prompt = tools.describe()
    assert "robot.measure" not in prompt
    assert tools.dispatch("measure", ["blue"], {"cams": "head"})["views"] == ["head"]
    assert mask["center"] == [50, 50]
    assert mask["box"] == [40, 45, 60, 55]
    found = tools.dispatch("measure", [mask], {})
    for item in (found, found["masks"], mask):
        [(pixels, label)] = tools.vision.outlines("head", [item])
        assert label == "blue block" and pixels.sum() == 231
    assert found["center"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert found["size"] == pytest.approx([0.20, 0.10, 0.0])
    assert found["top"] == 0 and found["grip_yaw"] == 90
    assert found["protrusion"] is None
    assert found["views"] == ["head", "left_wrist"]
    assert found["xyz"] == found["center_xyz"] == found["center"]
    assert found["on"] == "z 0.000"
    spot = tools.dispatch("to_world", ["head", [80, 30]], {})
    assert spot["xyz"] == pytest.approx([0.3, 0.2, 0])
    assert spot["source"] == "depth"
    assert spot["mm_per_px"] == pytest.approx(10)
    assert tools.dispatch("camera", ["left"], {})["name"] == "left_wrist"
    pixel = tools.dispatch("to_pixel", [spot["xyz"]], {})
    assert pixel == pytest.approx([80, 30])
    json.dumps(tools.calls, allow_nan=False)
    tools.dispatch("wait", [1], {})
    with pytest.raises(ValueError, match="Stale"):
        tools.dispatch("measure", [mask["id"]], {})
    renewed = tools.dispatch("measure", [json.loads(json.dumps(found))], {})
    assert renewed["id"] == found["id"] and renewed["masks"]["head"]["id"] != mask["id"]
    assert len(tools.dispatch("things", [], {})) == 2
    assert tools.dispatch("things", [], {})[-1] == renewed
    assert tools.dispatch("find", [], {"at": [50, 50]})[0]["id"] != mask["id"]


def test_remeasure_after_motion_uses_new_pixels_and_refuses_ambiguous_identity():
    vision = Vision()
    head = scene()["head"]
    vision.set_views({"head": head})
    thing = vision.measure("blue block")
    head.rgb[:] = np.roll(head.rgb, 25, axis=1)
    vision.set_views({"head": head})
    moved = vision.measure(thing)
    assert moved["id"] == thing["id"]
    assert moved["center"] == pytest.approx([0.25, 0, 0])
    head.rgb[10:30, 10:30, 2] = 255
    vision.set_views({"head": head})
    with pytest.raises(NotFound, match="Multiple matches"):
        vision.measure(thing)
    head.rgb.fill(0)
    vision.set_views({"head": head})
    with pytest.raises(NotFound, match="No matching object"):
        vision.measure(moved)
    assert vision.things() == [moved]
    with pytest.raises(ValueError, match="Unknown Thing"):
        vision.measure(dict(thing, id=99))


def test_cross_camera_association_checks_geometry_and_camera_aliases():
    vision = Vision()
    views = scene()
    wrist = views["left_wrist"]
    wrist.rgb[42:52, 4:16, 2] = 255
    vision.set_views(views)
    seed = vision.find("head", "blue")[0]
    left = vision.find("left", "blue")
    assert left[0]["cam"] == "left_wrist"
    found = vision.measure(seed, cams=["head", "left"])
    assert found["masks"]["left_wrist"]["center"] == [50, 50]
    clicked = vision.measure(("head", (50, 50)))
    assert clicked["views"] == found["views"] and clicked["protrusion"] is None
    again = vision.measure(found)
    assert again["id"] == found["id"]
    assert again["masks"]["left_wrist"]["center"] == [50, 50]
    with pytest.raises(NotFound, match="Inconsistent"):
        vision.measure([seed, left[0]])
    with pytest.raises(ValueError, match="second camera"):
        vision.to_world("left", [50, 50], pair=("left_wrist", [50, 50]))
    # A physical camera actually named 'left' takes precedence over the alias.
    other = scene()["head"]
    other.depth.fill(0.7)
    vision.set_views({**views, "left": other})
    assert vision.find("left", "blue")[0]["cam"] == "left"
    with pytest.raises(NotFound, match="Inconsistent"):
        vision.measure("blue", cams=["head", "left"])
    other.depth.fill(1)
    assert vision.measure("blue", cams=["head", "left"])["views"] == ["head", "left"]


def test_unlabelled_measurement_reprojects_the_click_after_camera_motion():
    vision = Vision()
    head = scene()["head"]
    vision.set_views({"head": head})
    clicked = vision.measure(("head", (50, 50)))
    head.world_from_camera[0, 3] = 0.25
    head.rgb[:] = np.roll(head.rgb, -25, axis=1)
    vision.set_views({"head": head})
    updated = vision.measure(clicked)
    assert updated["center"] == pytest.approx(clicked["center"], abs=1e-6)
    assert updated["masks"]["head"]["center"] == [25, 50]
    head.rgb[45:56, 15:36] = [255, 0, 0]
    vision.set_views({"head": head})
    with pytest.raises(NotFound, match="changed"):
        vision.measure(clicked)
    assert vision.things() == [updated]
    head.rgb.fill(0)
    vision.set_views({"head": head})
    with pytest.raises(NotFound):
        vision.measure(clicked)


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


def test_measure_rejects_occluder_depth_at_mask_edge_and_isolated_spikes():
    head = scene()["head"]
    head.K[0, 2] = 0
    vision = Vision()
    vision.set_views({"head": head})
    expected = vision.measure("blue")
    # The near surface outside the mask bleeds into one row of the object.
    head.depth[43:46, 41:47] = 0.6
    head.depth[50, 55] = 1.8
    before = head.depth.copy()
    block = vision.measure("blue")
    assert block["center"] == pytest.approx(expected["center"])
    assert block["size"] == pytest.approx(expected["size"])
    assert block["top"] == expected["top"]
    np.testing.assert_array_equal(head.depth, before)


def test_measure_keeps_a_narrow_surface_without_matching_exterior_depth():
    head = scene()["head"]
    head.K[0, 2] = 0
    head.depth[45, 40:61] = 0.8
    vision = Vision()
    vision.set_views({"head": head})
    block = vision.measure("blue")
    assert block["top"] == pytest.approx(0.2)
    assert block["size"][0] == pytest.approx(0.28)


def _post_view():
    """Off-axis view of a cylindrical post on a flat plate, with its side in shadow."""
    head = scene()["head"]
    head.K[:] = [[260, 0, -80], [0, 260, 50], [0, 0, 1]]
    y, x = np.indices(head.depth.shape)
    u, v = (x + 80) / 260, (50 - y) / 260
    # Intersect the optical ray (u*d, v*d, 1-d) with the wall and the top face.
    cx, radius, top_depth = 0.45, 0.032, 0.91
    a = u**2 + v**2
    disc = (cx * u) ** 2 - a * (cx**2 - radius**2)
    near = (cx * u - np.sqrt(np.maximum(0, disc))) / a
    side = (disc >= 0) & (near > top_depth) & (near < 1)
    head.depth[side] = near[side]
    cap = (u * top_depth - cx) ** 2 + (v * top_depth) ** 2 <= radius**2
    head.depth[cap] = top_depth
    head.rgb[15:86, 15:86, 2] = 255
    head.rgb[side] = 0
    return head, side


def test_measure_round_protrusion_from_sensor_depth_only():
    from alohamini.agents._cell_robot import Result, feedback

    head, _ = _post_view()

    def infer(rgb, fx):
        return head.depth

    infer.source = "estimate"
    backend = SimpleNamespace(
        cameras=lambda: {"head": head}, describe=lambda: "robot", supports_grasp_center=True
    )
    tools = RobotTools(backend, Vision(estimator=infer), "Inspect")
    result = tools.dispatch("measure", ["blue"], {})
    assert result["center"] == pytest.approx([0.5, 0, 0.045])
    assert result["grip_yaw"] == 0 and not result["round"]
    assert result["protrusion"]["center"] == pytest.approx([0.45, 0, 0.045])
    assert result["protrusion"]["width_m"] == pytest.approx(0.064)
    assert "thing.protrusion" not in tools.describe()
    assert feedback("measure", Result(result)).protrusion["width_m"] == pytest.approx(0.064)
    assert tools.dispatch("estimate_3d", [], {"target": "blue"})["protrusion"] is None


@pytest.mark.parametrize("problem", ["edge", "rim", "missing", "occluded", "irregular"])
def test_measure_refuses_unsupported_protrusion(problem):
    head, side = _post_view()
    y, x = np.indices(head.depth.shape)
    if problem == "edge":
        head.rgb[:, :27] = 0
    elif problem == "rim":
        head.depth[(x - 49) ** 2 + (y - 50) ** 2 < 6**2] = np.nan
    elif problem == "missing":
        head.depth[side] = np.nan
    elif problem == "occluded":
        head.depth[side] = 0.76
    else:
        head.depth[side & (x % 2 == 0)] += 0.008
    vision = Vision()
    vision.set_views({"head": head})
    assert vision.measure("blue")["protrusion"] is None


def test_measure_distinguishes_round_square_and_uncertain_footprints():
    from alohamini.agents._cell_robot import Result, feedback

    head = scene()["head"]
    vision = Vision()
    y, x = np.indices(head.rgb.shape[:2]) - 50

    def measure(mask):
        head.rgb[:] = 0
        head.rgb[mask, 2] = 255
        vision.set_views({"head": head})
        return vision.measure("blue")

    circle = measure(x**2 + y**2 <= 20**2)
    assert circle["round"] is True and circle["grip_yaw"] is None
    square = measure(abs(x) + abs(y) <= 26)
    assert square["round"] is False
    assert abs(square["grip_yaw"]) == pytest.approx(45)
    mask = np.zeros_like(x, dtype=np.uint8)
    corners = np.array([[50, 25], [74, 42], [65, 70], [35, 70], [26, 42]], np.int32)
    cv2.fillConvexPoly(mask, corners, 1)
    polygon = measure(mask > 0)
    assert polygon["round"] is False and polygon["grip_yaw"] is None

    cached = feedback("things", [Result(item) for item in vision.things()])
    assert cached[0].round and cached[0].grip_yaw is None
    assert abs(cached[1].grip_yaw) == pytest.approx(45)
    assert not cached[2].round and cached[2].grip_yaw is None


def test_colour_search_ignores_specks_but_keeps_distinct_objects_and_prompts():
    head = scene()["head"]
    head.rgb[8:48, 65:95, 2] = 255
    head.rgb[3, 8:15, 2] = 255
    head.rgb[16, 20, 2] = 255
    vision = Vision()
    vision.set_views({"head": head})
    assert [m["area"] for m in vision.find(text="blue")] == [1200, 231]
    with pytest.raises(ValueError, match="Multiple matches"):
        vision.measure("blue")
    assert vision.find(at=[8, 3])[0]["area"] == 7
    assert vision.find(box=[16, 14, 22, 19])[0]["area"] == 1
    head.rgb[8:, 40:, 2] = 0
    assert [m["area"] for m in vision.find(text="blue")] == [7, 1]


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
    mask[46:] = 0
    line = measure_object([(view, mask)])
    assert line["grip_yaw"] is None and line["round"] is False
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
    assert found["protrusion"] is None
    assert found["err_mm"] == pytest.approx(10, abs=0.2)
    assert found["center"] == pytest.approx([0, 0, 0], abs=0.01)
    assert found["size"] == pytest.approx([0.2, 0.1, 0.08], abs=0.02)
    assert vision.measure("蓝色方块")["size"] == found["size"]
    seed = vision.find("head", "blue")[0]
    assert vision.measure(seed, cams="all")["size"] == found["size"]
    vision.set_views(scene(depth=False))
    assert vision.measure(found)["size"] == found["size"]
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


def test_look_projects_pixels_and_world_marks_in_original_camera_coordinates():
    views = scene()
    original = views["head"].rgb.copy()
    tools = RobotTools(SimpleNamespace(cameras=lambda: views), Vision(), "Inspect")
    (mask,) = tools.dispatch("find", ["head", "blue"], {})
    region = {"crop": [90, 90, 10, 10], "zoom": 2}
    tools.look(
        "all",
        masks=mask,
        grid=True,
        marks=[{"world": [0, 0, 0]}, (50, 50, "pixel"), (2, 2, "outside")],
        **region,
    )
    (name, head, info), (_, wrist, _) = tools.pictures
    assert name == "head" and head.shape == wrist.shape == (160, 160, 3)
    assert len(info["overlays"]) == 1 and "outside" in info["overlays"][0]
    assert info["crop"] == region["crop"]
    tools.look("all", tile=True, masks=mask, note="pair", **region)
    label, tile, meta = tools.pictures[-1]
    assert label == "tile" and tile.shape == (160, 326, 3)
    assert meta["note"] == "pair" and np.all(tile[:, 160:166] == 255)
    assert tile[80, 80, 0] > 0
    # Enlarged crops must show original pixel coordinates on both sides of each axis.
    tools.look("head", crop=region["crop"], zoom=4, grid=True)
    _, grid, _ = tools.pictures[-1]
    white = grid.min(axis=2) > 140
    assert white[:14, 122:143].any() and white[-14:, 122:143].any()
    assert white[107:122, :24].any() and white[107:122, -30:].any()
    np.testing.assert_array_equal(original, views["head"].rgb)
    with pytest.raises(ValueError, match="Crop"):
        tools.look(crop=[0, 0, 1, 1])
    with pytest.raises(ValueError, match="Zoom"):
        tools.look(zoom=float("nan"))


def test_sam3_cli_uses_workspace_checkpoint(tmp_path, monkeypatch):
    from alohamini import cli
    from alohamini.perception import sam3_service

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    path = tmp_path / "pretrained/sam3/sam3.pt"
    path.parent.mkdir(parents=True)
    path.touch()
    model = Mock()
    server = Mock(server_port=18300)
    launch = Mock(return_value=nullcontext(server))
    monkeypatch.setattr(sam3_service, "Sam3", model)
    monkeypatch.setattr(sam3_service, "sam3_server", launch)
    assert cli.main(["perception", "sam3", "--cache-images", "2"]) == 0
    model.assert_called_once_with(path)
    launch.assert_called_once_with(model.return_value, 18300, cache_images=2)
    server.serve_forever.assert_called_once_with()
    assert cli.main(["perception", "sam3", "--checkpoint", str(tmp_path / "missing")]) == 1
    model.assert_called_once()


def test_sam3_local_model_keeps_cached_features_across_prompt_types(monkeypatch):
    import sys

    from alohamini.perception.sam3_service import Sam3

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    model = Mock()
    builder = Mock(return_value=model)
    processor = Mock(model=model)
    processor.set_image.return_value = {"backbone_out": {"image": "cached"}}

    def text_result(text, state):
        state["backbone_out"]["text"] = text
        state.update(masks=torch.ones((1, 1, 9, 11), dtype=torch.bool), scores=torch.tensor([0.75]))
        return state

    processor.set_text_prompt.side_effect = text_result
    model.predict_inst.return_value = (np.ones((1, 9, 11)), np.array([0.95]), None)
    monkeypatch.setitem(
        sys.modules, "sam3.model_builder", SimpleNamespace(build_sam3_image_model=builder)
    )
    monkeypatch.setitem(
        sys.modules,
        "sam3.model.sam3_image_processor",
        SimpleNamespace(Sam3Processor=Mock(return_value=processor)),
    )
    engine = Sam3("local.pt")
    builder.assert_called_once_with(
        device="cuda",
        checkpoint_path="local.pt",
        load_from_HF=False,
        enable_inst_interactivity=True,
    )
    state = engine.encode(np.zeros((9, 11, 3), np.uint8))
    masks, scores = engine.predict(
        state, text="mug", points=None, labels=None, box=None, multimask=False
    )
    assert masks.shape == (1, 9, 11) and scores.tolist() == [0.75]
    assert state == {"backbone_out": {"image": "cached"}}
    engine.predict(state, text=None, points=[[2, 3]], labels=[1], box=[1, 1, 5, 5], multimask=False)
    options = model.predict_inst.call_args.kwargs
    assert options["point_coords"].tolist() == [[2, 3]] and options["point_labels"].tolist() == [1]
    assert options["box"].tolist() == [1, 1, 5, 5] and not options["multimask_output"]


def test_sam3_receives_rgb_prompt_and_closes():
    from alohamini.perception.sam3 import Sam3Error
    from alohamini.perception.sam3_service import sam3_server

    views = scene()
    encodings, prompts = [], []

    class Model:
        def encode(self, rgb):
            encodings.append(rgb.copy())
            return rgb[..., 2] > 0

        def predict(self, mask, **prompt):
            prompts.append(prompt)
            if prompt["text"] == "fail":
                raise RuntimeError("failed inference")
            return [mask, mask], [0.5, 0.75]

    with sam3_server(Model(), 0, cache_images=1) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        vision = Vision(f"http://127.0.0.1:{server.server_port}")
        try:
            vision.check_ready()
            assert vision.supports_text_queries
            vision.set_views(views)
            (item,) = vision.find(text="a mug")
            assert item["score"] == 0.75 and item["box"] == [40, 45, 60, 55]
            assert vision.measure(item["id"], cams="head")["views"] == ["head"]
            (click,) = vision.find(at=(50, 50))
            assert click["center"] == item["center"] and prompts[-1]["multimask"]
            vision.find(points=[[50, 50], [0, 0]], labels=[1, 0], box=[35, 40, 65, 60])
            assert prompts[-1]["labels"] == [1, 0] and not prompts[-1]["multimask"]
            assert len(encodings) == 1
            np.testing.assert_array_equal(encodings[0], views["head"].rgb)
            vision.find("left_wrist", box=[20, 20, 70, 70])
            vision.find(text="a mug")
            assert len(encodings) == 3  # Re-upload after the server evicts the head frame.
            with pytest.raises(ValueError, match="refused"):
                vision.find(points=[[0, 0]], labels=[0])
            with pytest.raises(Sam3Error) as failure:
                vision.find(text="fail")
            assert failure.value.status == 500
        finally:
            vision.close()
            server.shutdown()
            thread.join()
    assert not vision.supports_text_queries


def test_sam3_rejects_mismatched_images_and_unavailable_servers(monkeypatch):
    import httpx

    from alohamini.perception.sam3 import Sam3Error

    vision = Vision("http://127.0.0.1:18300")
    vision.set_views(scene())
    # SHA-256 of "101x101:" followed by the head image's contiguous RGB bytes.
    key = "2decc035127a885553987084950b6e2b5dc2f19daa09b7e484c829e06aca3f2f"
    responses = iter(
        [
            httpx.Response(200, json={"ok": False}),
            httpx.Response(200, json={"image_id": "wrong"}),
            httpx.Response(200, json={"image_id": key}),
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(200, json={"masks": [{"score": 0.9, "png_b64": "broken"}]}),
            httpx.Response(200, content=b"not-json"),
            httpx.Response(200, json=[]),
            httpx.Response(200, json={}),
        ]
    )
    monkeypatch.setattr(vision._sam._http, "request", lambda *a, **kw: next(responses))
    try:
        with pytest.raises(RuntimeError, match="not ready"):
            vision.check_ready()
        with pytest.raises(Sam3Error, match="incorrect image ID"):
            vision.find(text="a mug")
        with pytest.raises(Sam3Error, match="busy") as exc:
            vision.find(text="a mug")
        assert exc.value.status == 503
        with pytest.raises(Sam3Error, match="Invalid SAM3 mask"):
            vision.find(text="a mug")
        for problem in (
            "Invalid SAM3 segment response",
            "Expected JSON object",
            "Missing SAM3 masks",
        ):
            with pytest.raises(Sam3Error, match=problem):
                vision.find(text="a mug")
        monkeypatch.setattr(
            vision._sam._http, "request", Mock(side_effect=httpx.ReadTimeout("offline"))
        )
        with pytest.raises(Sam3Error, match="unavailable"):
            vision.check_ready()
    finally:
        vision.close()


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
    assert found["round"] is measured["round"] is False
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
