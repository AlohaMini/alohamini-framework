"""Public geometry commands, interrupted runs and the shared alignment frame."""

import json
import subprocess
import sys
import venv
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
import torch
from PIL import Image
from video2sim import cli
from video2sim.artifacts import MAP2_FRAMES, MAP2_PREDICTIONS, prerequisites


def test_stage_uses_selected_interpreters_dependencies(tmp_path, monkeypatch):
    child = tmp_path / "viewer"
    venv.EnvBuilder(with_pip=True).create(child)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    # pip is installed separately in both environments. The viewer only needs
    # the geometry environment's video2sim package to find a pipeline stage.
    probe = """
import sys
from pathlib import Path
import pip
from video2sim import artifacts
assert Path(pip.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), pip.__file__
assert Path(artifacts.__file__).resolve() == Path(sys.argv[1]), artifacts.__file__
"""
    stage_module = Path(cli.__file__).resolve().with_name("artifacts.py")
    cli.run_stage("scene", [str(child / "bin/python"), "-c", probe, str(stage_module)])


def test_default_pipeline_and_interrupted_extract(tmp_path, monkeypatch):
    assert cli.DEFAULTS["lingbot_backend"] == "v2"
    assert prerequisites(cli.DEFAULT_UNTIL) == {
        "extract",
        "lingbot_infer",
        "fuse",
        "refine",
        "scene_prep",
    }
    root = tmp_path / "run"
    source = tmp_path / "video.mp4"
    source.write_bytes(b"input video")
    calls = []

    def partial_extract(stage, cmd):
        calls.append(cmd)
        frames = root / "frames"
        frames.mkdir(exist_ok=True)
        (frames / "f_0001.jpg").write_bytes(b"one frame")
        if len(calls) == 1:
            raise KeyboardInterrupt
        (frames / "f_0002.jpg").write_bytes(b"second frame")

    monkeypatch.setattr(cli, "run_stage", partial_extract)
    with pytest.raises(KeyboardInterrupt):
        cli.run_pipeline(source, root, cli.DEFAULTS, until_stage="extract")
    cli.run_pipeline(source, root, cli.DEFAULTS, until_stage="extract")
    cli.run_pipeline(None, root, cli.DEFAULTS, until_stage="extract")
    assert len(calls) == 2 and "--force" in calls[1]
    (root / "frames/f_0002.jpg").unlink()
    cli.run_pipeline(source, root, cli.DEFAULTS, until_stage="extract")
    assert len(calls) == 3
    other = tmp_path / "other.mp4"
    other.write_bytes(b"another source")
    with pytest.raises(ValueError, match="different video"):
        cli.run_pipeline(other, root, cli.DEFAULTS, until_stage="extract")


def test_real_ffmpeg_and_failed_replacement(tmp_path):
    from video2sim.extract import extract_frames

    video = tmp_path / "video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=64x48:rate=8:duration=1",
            "-threads",
            "1",
            str(video),
        ],
        check=True,
    )
    out = tmp_path / "frames"
    assert extract_frames(video, out) == (8, (64, 48))
    old = (out / "f_0001.jpg").read_bytes()
    video.write_bytes(b"invalid")
    with pytest.raises((SystemExit, subprocess.CalledProcessError)):
        extract_frames(video, out, force=True)
    assert (out / "f_0001.jpg").read_bytes() == old and len(list(out.glob("*.jpg"))) == 8


def test_floor_is_below_camera_even_with_larger_ceiling_and_wall():
    from video2sim.refine import find_floor

    def grid(n, m):
        return np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, m))

    fx, fy = grid(35, 35)
    wx, wz = grid(70, 50)
    cx, cy = grid(80, 75)
    points = np.concatenate(
        [
            np.stack([fx, fy, fx * 0], -1).reshape(-1, 3),
            np.stack([wx * 0 + 2, wx, wz + 1], -1).reshape(-1, 3),
            np.stack([cx, cy, cx * 0 + 2.8], -1).reshape(-1, 3),
        ]
    )
    cams = np.array([[0, 0, 1.4], [0.2, 0, 1.4], [0.4, 0.05, 1.4]])
    up, offset = find_floor(points, cams, np.array([0, 0, 1]))
    assert up[2] > 0.99 and abs(offset) < 0.03


def test_fuse_to_collider_and_resume(tmp_path):
    # Cameras look down onto a plane at z=1 in raw reconstruction coordinates.
    frames = tmp_path / MAP2_FRAMES
    frames.mkdir(parents=True)
    for i in range(8):
        Image.new("RGB", (80, 64), (160, 80, 40)).save(frames / f"f_{i + 1:06d}.jpg")
    poses = torch.eye(4)[:3].repeat(8, 1, 1)
    poses[:, 0, 3] = torch.linspace(0, 0.06, 8)
    K = torch.tensor([[65.0, 0, 40], [0, 65, 32], [0, 0, 1]]).repeat(8, 1, 1)
    torch.save(
        {
            "predictions": {
                "extrinsic": poses,
                "intrinsic": K,
                "depth": torch.ones(8, 64, 80, 1),
                "depth_conf": torch.full((8, 64, 80), 6.0),
            }
        },
        tmp_path / MAP2_PREDICTIONS,
    )
    cfg = tmp_path / "geometry.json"
    cfg.write_text(
        json.dumps(
            {
                "stage_args": {
                    "fuse": {"voxel": 0.012, "sdf_trunc": 0.04},
                    "refine": {"world-up": [0, 0, -1], "camera-height": 1.6, "min-island-tris": 10},
                    "scene_prep": {"tris": 350},
                }
            }
        )
    )
    cmd = [
        sys.executable,
        "-m",
        "video2sim",
        "run",
        "--from",
        "fuse",
        "--workdir",
        str(tmp_path),
        "--config",
        str(cfg),
    ]
    subprocess.run(cmd, check=True)
    mesh = o3d.io.read_triangle_mesh(str(tmp_path / "final_mesh.ply"))
    collider = tmp_path / "collider.npz"
    with np.load(collider) as c, np.load(tmp_path / "final_align.npz") as a:
        assert a["R"][2, 2] < -0.99
        assert a["T"][2, 3] == pytest.approx(1.6, abs=0.02)
        assert 0 < len(c["F"]) <= 350 < len(mesh.triangles)
        assert c["F"].min() >= 0 and c["F"].max() < len(c["V"])
        assert np.abs(c["V"][:, 2]).max() < 0.03
    old = collider.stat().st_mtime_ns
    subprocess.run(cmd, check=True)
    assert collider.stat().st_mtime_ns == old
    subprocess.run([*cmd, "--force", "--until", "fuse"], check=True)
    stale = subprocess.run([*cmd, "--from", "scene_prep"], capture_output=True, text=True)
    assert stale.returncode and "needs completed refine" in stale.stderr


def test_usd_uses_the_same_alignment_and_survives_moving_the_scene(tmp_path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from video2sim.scene import build_scene

    root = tmp_path / "original"
    root.mkdir()
    asset = root / "visual.usda"
    source = Usd.Stage.CreateNew(str(asset))
    model = UsdGeom.Xform.Define(source, "/Visual")
    source.SetDefaultPrim(model.GetPrim())
    UsdGeom.Xform.Define(source, "/Visual/ReferencedChild")
    source.GetRootLayer().Save()
    del source
    transform = np.diag([2.0, 2.0, 2.0, 1.0])
    transform[:3, 3] = [1.0, 2.0, 3.0]
    np.savez(root / "align.npz", T=transform)
    np.savez(
        root / "collider.npz",
        V=np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]], np.float32),
        F=np.array([[0, 1, 2]], np.int32),
    )
    build_scene(asset, root / "align.npz", root / "collider.npz", None, root / "scene/scene.usd")
    moved = root.rename(tmp_path / "moved")
    stage = Usd.Stage.Open(str(moved / "scene/scene.usd"))
    assert stage.GetPrimAtPath("/World/Env/ReferencedChild").IsValid()
    cache = UsdGeom.XformCache()
    visual = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Env"))
    assert visual.Transform(Gf.Vec3d(1, 1, 1)) == Gf.Vec3d(3, 4, 5)
    collider = stage.GetPrimAtPath("/World/EnvCollider")
    assert collider.HasAPI(UsdPhysics.CollisionAPI)
    assert cache.GetLocalToWorldTransform(collider) == Gf.Matrix4d(1)
