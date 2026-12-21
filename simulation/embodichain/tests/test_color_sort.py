import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import trimesh
from alohamini_embodichain import agent, cli, color_sort
from alohamini_embodichain.tangram import TangramScene


def test_color_sort_builds_one_example_and_a_nearby_pickup_for_each_arm(
    monkeypatch, tmp_path, capsys
):
    shapes = {
        "short_block": trimesh.creation.cylinder(radius=0.0225, height=0.045),
        "long_block": trimesh.creation.box(extents=[0.09, 0.045, 0.045]),
    }
    kit = SimpleNamespace(mesh=shapes.__getitem__, path=lambda n: tmp_path / n, source_hashes={})
    monkeypatch.setattr(color_sort, "load_kit", lambda *_: kit)
    scene = agent.Backend("color-sort", seed=42).scene
    assert scene.studio is TangramScene.studio
    description = scene.description()
    assert description["recipe"] == "alohamini_printed_color_sort_v4"
    assert description["environment"] == TangramScene.studio.description()
    assert cli.main(["generate", "color-sort", "--seed", "42", "--episodes", "2"]) == 0
    first, second = json.loads(capsys.readouterr().out)
    assert first == json.loads(json.dumps(description))
    assert first["blocks"] != second["blocks"]
    bodies = {b.uid: b for b in scene.entities}
    assert {obj.uid for obj in scene.studio.furniture()} <= bodies.keys()
    assert len(scene.blocks) == 4
    for side, color in (("left", "green"), ("right", "blue")):
        basket = bodies[f"{side}_basket"]
        assert basket.shape.collision.approximation == "triangle_mesh"
        assert basket.body_type == "static"
        pair = sorted((b for b in scene.blocks if b.color == color), key=lambda b: b.preloaded)
        loose, example = pair
        for block in pair:
            assert block.side == side
            assert np.sign(block.drop_xy[1]) == np.sign(basket.init_pos[1])
            assert bodies[block.uid].body_type == "dynamic"
            assert bodies[block.uid].shape.collision.approximation == "convex_hull"
        assert not loose.preloaded and example.preloaded
        assert 0 < abs(loose.start_xy[1]) < abs(basket.init_pos[1])
        assert loose.start_xy[0] + loose.hull[:, 0].max() < basket.init_pos[0] - 0.115
        assert (
            loose.drop_xy[0] + loose.hull[:, 0].max()
            < example.start_xy[0] + example.hull[:, 0].min()
        )
        assert bodies[example.uid].init_pos[2] > bodies[loose.uid].init_pos[2]


def test_color_sort_checks_entire_print_against_the_assigned_basket_over_time():
    hull = np.array(list(product([-0.045, 0.045], [-0.0225, 0.0225], [0.0, 0.045])))
    basket = np.eye(4)
    basket[:3, 3] = [0.25, 0.22, 0.75]
    pose = basket.copy()
    pose[2, 3] += 0.003806

    def check(*poses):
        return color_sort._basket_result(poses, basket, hull)

    at_rest = check(pose, pose)
    assert at_rest["inside"] and at_rest["on_basket_floor"] and at_rest["settled"]
    edge = pose.copy()
    edge[0, 3] += 0.085
    assert not check(edge)["inside"]  # Centre is inside, the long block overhangs the rim.
    wrong_basket = pose.copy()
    wrong_basket[1, 3] *= -1
    assert not check(wrong_basket)["inside"]
    assert not check(basket)["on_basket_floor"]  # Bottom on the table below the mesh floor.
    moved = pose.copy()
    moved[0, 3] += 0.005
    assert not check(pose, moved, pose)["settled"]


def test_sort_requires_full_lift_and_settling_times(monkeypatch):
    hull = np.array(list(product([-0.02, 0.02], [-0.02, 0.02], [0.0, 0.045])))
    poses, blocks = {}, []

    def at(x, y, height):
        pose = np.eye(4)
        pose[:3, 3] = [x, y, color_sort.TABLE_Z + height]
        return pose

    for side, (x, y) in color_sort._BASKETS.items():
        poses[side + "_basket"] = at(x, y, 0)
        for preloaded, dx in [(True, 0.05), (False, -0.045)]:
            uid = side + ("_example" if preloaded else "_block")
            poses[uid] = at(x + dx, y, color_sort._FLOOR)
            blocks.append(
                SimpleNamespace(
                    uid=uid,
                    side=side,
                    hull=hull,
                    preloaded=preloaded,
                    start_xy=(x - 0.21, y),
                    drop_xy=(x + dx, y),
                )
            )
    scene = SimpleNamespace(blocks=blocks, description=dict)
    monkeypatch.setattr(color_sort, "_pose", lambda world, uid: poses[uid].copy())
    for raised in (4, 5):
        score = color_sort.SortScore(None, scene)
        for side, (x, y) in color_sort._BASKETS.items():
            poses[side + "_block"] = at(x - 0.105, y, 0.11)
        for _ in range(raised):
            score.observe()
        for side, (x, y) in color_sort._BASKETS.items():
            poses[side + "_block"] = at(x - 0.045, y, color_sort._FLOOR)
        for _ in range(10):
            score.observe()
        assert not score.report({"reached": True})["success"]
        score.observe()
        assert score.report({"reached": True})["success"] == (raised == 5)
