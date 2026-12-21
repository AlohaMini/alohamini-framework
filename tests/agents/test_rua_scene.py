"""Exercise the upstream scene with synthetic camera data and local SAM3 protocol replies."""

from contextlib import closing
from dataclasses import replace
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.perception.projection import CameraView
from alohamini.perception.sam3_service import sam3_server


@pytest.fixture
def api():
    pytest.importorskip("rua_harness")
    from alohamini.agents.fast_rua import scene

    return scene


def _view():
    pose = np.diag([1.0, -1, -1, 1])
    pose[:3, 3] = [0.3, -0.2, 1]
    rgb = np.zeros((101, 101, 3), dtype=np.uint8)
    rgb[39:50, 28:59, 2] = 255
    k = np.array([[100, 0, 43], [0, 95, 44], [0, 0, 1]])
    return CameraView(rgb, k, pose, np.full(rgb.shape[:2], 0.8, np.float32))


@pytest.fixture
def sam_url():
    engine = SimpleNamespace(
        encode=lambda rgb: rgb[:, :, 2] > 0, predict=lambda mask, **kw: ([mask], [0.98])
    )
    with sam3_server(engine, 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_official_spots_camera_and_look_without_segmentation(api):
    head = _view()
    pose = head.world_from_camera.copy()
    pose[0, 3] += 0.08
    wrist = replace(head, world_from_camera=pose, depth=None)
    tools = SimpleNamespace(views={"head": head, "left_wrist": wrist})
    images = []
    with closing(api.Scene(tools, None, lambda *x: images.append(x), sam3_url=None)) as scene:
        call = scene.dispatch
        assert not scene.perception and not scene.robot_mask_available
        info = call("camera", (), {})
        assert isinstance(info, api.R.CameraInfo)
        assert info.position == pytest.approx((0.2, 0.3, 1))
        assert info.k == head.K.tolist()
        assert info.center_px == (43, 44) and info.fy_px == 95
        point = call("to_world", ("head", (53, 63)), {})
        assert isinstance(point, api.R.Spot)
        assert point.xyz == pytest.approx((0.36, 0.38, 0.2))
        assert call("to_pixel", (point, "left"), {}) == (43, 63)
        plane = call("to_world", ("left", (43, 63)), {"z": 0.2})
        pair = call("to_world", ("left", (43, 63)), {"pair": ("head", (53, 63))})
        assert plane.xyz == pair.xyz == point.xyz
        with pytest.raises(api.Refused, match="depth"):
            call("to_world", ("left", (43, 63)), {})
        with pytest.raises(api.Refused, match="Unknown visual tool"):
            call("depth", (), {})
        with pytest.raises(api.Refused, match="SAM3"):
            call("find", ("head", "blue"), {})
        with pytest.raises(api.Refused, match="SAM3"):
            call("measure", ("blue",), {})
        assert not call("things", (), {})
        picture = call("look", ("all",), {"tile": True, "marks": [("world", point.xyz)]})
        assert isinstance(picture, api.R.Picture) and not picture.notes
        assert len(images) == 1 and images[0][1].shape[1] > head.rgb.shape[1]
        assert "side by side" in images[0][2]


def test_rgb_only_camera_has_no_fabricated_pose_or_depth(api, sam_url):
    head = CameraView(_view().rgb)
    tools = SimpleNamespace(views={"head": head})
    motion = SimpleNamespace(hands=dict)
    with closing(api.Scene(tools, motion, lambda *args: None, sam3_url=sam_url)) as scene:
        call = scene.dispatch
        assert np.array_equal(call("image", (), {}), head.rgb)
        (mask,) = call("find", ("head", "block"), {})
        assert isinstance(mask, api.R.Mask)
        assert call("look", (), {"masks": [mask]}).cams == ["head"]
        with pytest.raises(api.Refused, match="RGB-D"):
            call("measure", (mask,), {})
        with pytest.raises(api.Refused, match="calibrated"):
            call("camera", (), {})
        with pytest.raises(api.Refused, match="calibrated"):
            call("to_world", ("head", (43, 44)), {"z": 0.2})


def test_sam_masks_and_tracked_measurements_use_live_rgbd(api, sam_url):
    head = _view()
    tools = SimpleNamespace(views={"head": head, "left_wrist": replace(head, depth=None)})
    tcp = np.eye(4)
    tcp[:3, 3] = [0.2, 0.3, 0.2]
    hand = SimpleNamespace(holding=True)
    motion = SimpleNamespace(
        hands=lambda: {"right": lambda: tcp},
        state=lambda: api.R.Status(step=4, step_limit=120, arms={"right": hand}),
    )
    with closing(api.Scene(tools, motion, lambda *args: None, sam3_url=sam_url)) as scene:
        call = scene.dispatch
        assert isinstance(scene.scene, api.DepthScene)
        assert isinstance(scene.views()["head"], api.DepthView)
        (mask,) = call("find", ("head", "block"), {})
        (other,) = call("find", ("left", "block"), {})
        with pytest.raises(api.Refused, match="RGB-D"):
            call("measure", (other,), {})
        thing = call("measure", (mask,), {})
        assert isinstance(thing, api.R.Thing) and thing.views == ["head"]
        assert thing.center == pytest.approx([0.2, 0.3, 0.2])
        assert thing.grip_yaw == pytest.approx(0)
        assert call("things", (), {})[0] is thing
        scene.after_motion(4)
        assert scene.scene.by_hand == {thing.id: "right"}
        with pytest.raises(api.Refused, match="not known"):
            call("measure", (mask,), {})
        hand.holding = False
        tcp[0, 3] += 0.04
        tools.views["head"] = replace(head, rgb=np.roll(head.rgb, 5, axis=0))
        scene.after_motion(5)
        assert not scene.scene.carried
        moved = call("measure", (thing,), {})
        assert moved.id == thing.id and moved.center[0] > thing.center[0] + 0.03
        assert moved.frame_ids["head"] != thing.frame_ids["head"]


def test_robot_mask_only_excludes_observed_robot_pixels(api, sam_url, tmp_path):
    from alohamini.agents.fast_rua.adapter import AlohaMiniSession

    head = _view()
    views = {"head": replace(head, robot_mask=head.rgb[:, :, 2] > 0)}
    backend = SimpleNamespace(cameras=lambda: views, state=dict, action_contract=dict, verdict=dict)
    metadata = dict(bench="embodichain", task="reach", seed=0, instruction="Inspect")
    events = []
    (tmp_path / "frames").mkdir()
    records = SimpleNamespace(dir=tmp_path, event=events.append, state=lambda event: None)
    with closing(AlohaMiniSession(backend, metadata)) as session:
        session.open(SimpleNamespace(sam3_url=sam_url), records, None)
        assert metadata["robot_mask"] and metadata["segmentation"] == "sam3"
        with np.load(tmp_path / events[0]["views"]["head"]) as frame:
            assert frame["robot_mask"].dtype == bool
            np.testing.assert_array_equal(frame["robot_mask"], views["head"].robot_mask)
        (mask,) = session.dispatch("find", ("head", "block"), {})
        assert mask.robot_share == 1
        assert not session.dispatch("measure", (mask,), {}).found
        point = session.dispatch("to_world", ("head", (43, 44)), {})
        assert "robot" in point.warning


def test_refused_motion_preserves_masks_and_real_ticks_expire_them(api, sam_url, tmp_path):
    from rua_harness.kernel.host import CallFailed

    from alohamini.agents.fast_rua.adapter import AlohaMiniSession

    state = {"step": 8}

    def wait(ticks):
        state["step"] += ticks

    events = []
    (tmp_path / "frames").mkdir()
    records = SimpleNamespace(dir=tmp_path, event=events.append, state=lambda event: None)
    backend = SimpleNamespace(
        cameras=lambda: {"head": _view()},
        state=state.copy,
        action_contract=lambda: {"control_fps": 30},
        verdict=dict,
        wait=wait,
    )
    metadata = dict(bench="embodichain", task="reach", seed=0, instruction="Inspect")
    with closing(AlohaMiniSession(backend, metadata)) as session:
        session.open(SimpleNamespace(sam3_url=sam_url), records, None)
        call = session.dispatch
        (mask,) = call("find", ("head", "block"), {})
        with pytest.raises(CallFailed) as error:
            call("goto", ("right",), {"pitch": 80})
        assert error.value.kind == "NotExecuted"
        assert call("measure", (mask,), {}).step == mask.seq == session.step == 8
        call("wait", (3,), {})
        with pytest.raises(CallFailed, match="too old"):
            call("measure", (mask,), {})
        (new,) = call("find", ("head", "block"), {})
        assert call("measure", (new,), {}).step == new.seq == session.step == 11
        assert len([e for e in events if e.get("kind") == "observation"]) == 2


def test_host_look_and_image_refresh_but_projection_uses_the_shown_frame(api, sam_url, tmp_path):
    from rua_harness.kernel.host import CallFailed

    from alohamini.agents.fast_rua.adapter import AlohaMiniSession

    head = _view()
    captures = []
    pictures = []

    def cameras():
        captures.append(len(captures) + 1)
        rgb = head.rgb.copy()
        rgb[:, :, 0] = captures[-1]
        return {"head": replace(head, rgb=rgb, depth=head.depth / captures[-1])}

    backend = SimpleNamespace(
        cameras=cameras, state=dict, action_contract=dict, verdict=dict, control_fps=30
    )
    metadata = dict(bench="host", task="inspect", seed=0, instruction="Inspect")
    (tmp_path / "frames").mkdir()
    records = SimpleNamespace(dir=tmp_path, event=lambda event: None, state=lambda event: None)
    with closing(AlohaMiniSession(backend, metadata)) as session:
        session.open(SimpleNamespace(sam3_url=sam_url), records, lambda *p: pictures.append(p))
        call = session.dispatch
        call("look", (), {})
        assert pictures[-1][1][0, 0, 0] == 2
        assert call("to_world", ("head", (43, 44)), {}).xyz[2] == pytest.approx(0.6)
        (mask,) = call("find", ("head", "block"), {})
        assert session.step is None
        for name, args, kind in (
            ("goto", (), "TypeError"),
            ("wait", (0,), "ValueError"),
            ("home", ("middle",), "RobotError"),
        ):
            with pytest.raises(CallFailed) as error:
                call(name, args, {})
            assert error.value.kind == kind
            assert captures == [1, 2]
            assert call("measure", (mask,), {}).found
        assert call("image", (), {})[0, 0, 0] == 3
        with pytest.raises(CallFailed, match="too old"):
            call("measure", (mask,), {})
        assert captures == [1, 2, 3]
