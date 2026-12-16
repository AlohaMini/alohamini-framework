"""Author an aligned USD scene and optionally open it in Isaac Sim."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

TAG = "[scene]"

# Splat-safe dome intensity: 1200+ overexposes the NuRec splat to white blur
# (approved GUI views used ~350-450).
DEFAULT_DOME_INTENSITY = 450.0


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def align_matrix(align_npz: Path) -> np.ndarray:
    """Row-vector 4x4 (p' = p @ M) from a refine align npz (R/floorz/scale).

    Maps the raw LingBot frame to upright + metric with the floor at z=0.
    """
    with np.load(align_npz) as align:
        if "T" in align:
            return align["T"].T
        matrix = np.eye(4)
        scale = float(align["scale"])
        matrix[:3, :3] = (align["R"] * scale).T
        matrix[3, 2] = -float(align["floorz"]) * scale
        return matrix


def write_scene(usdz, align_npz, collider_npz, robot, save_usd, dome_intensity):
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt

    for path in (usdz, align_npz, collider_npz, robot):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    save_usd.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=save_usd.parent, suffix=save_usd.suffix, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        stage = Usd.Stage.CreateNew(str(staging))
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        env = UsdGeom.Xform.Define(stage, "/World/Env")
        env.GetPrim().GetReferences().AddReference(os.path.relpath(usdz, save_usd.parent))
        env.ClearXformOpOrder()
        env.AddTransformOp().Set(Gf.Matrix4d(*align_matrix(align_npz).ravel().tolist()))

        with np.load(collider_npz) as data:
            points, faces = data["V"], data["F"]
        collider = UsdGeom.Mesh.Define(stage, "/World/EnvCollider")
        collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
        collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        collider.MakeInvisible()

        if robot is not None:
            prim = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
            prim.GetReferences().AddReference(os.path.relpath(robot, save_usd.parent))
        UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(float(dome_intensity))
        if not stage.GetRootLayer().Save():
            raise OSError(f"Could not write {save_usd}")
        del stage
        staging.replace(save_usd)
    finally:
        staging.unlink(missing_ok=True)
    _log(f"scene saved: {save_usd}")
    return save_usd


def build_scene(
    usdz, align_npz, collider_npz, robot, save_usd, dome_intensity=DEFAULT_DOME_INTENSITY, gui=False
):
    if not gui:
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            pass  # Isaac distributions may expose OpenUSD only after Kit startup.
        else:
            return write_scene(usdz, align_npz, collider_npz, robot, save_usd, dome_intensity)

    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": not gui, "renderer": "RayTracedLighting", "width": 1600, "height": 1000}
    )
    try:
        write_scene(usdz, align_npz, collider_npz, robot, save_usd, dome_intensity)
        if gui:
            import omni.usd
            from isaacsim.core.utils.extensions import enable_extension

            enable_extension("omni.usd.schema.omni_nurec_types")
            if not omni.usd.get_context().open_stage(str(save_usd.resolve())):
                raise OSError(f"Isaac Sim could not open {save_usd}")
            while app.is_running():
                app.update()
    finally:
        app.close()
    return save_usd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m video2sim.scene",
        description="video2sim: assemble splat + collider + robot Isaac scene "
        "(run under /path/to/isaac-env/bin/python).",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="pipeline working dir; default root for other paths",
    )
    ap.add_argument(
        "--usdz",
        type=Path,
        default=None,
        help="NuRec splat usdz (default: WORKDIR/export/scene.usdz)",
    )
    ap.add_argument(
        "--align-npz",
        type=Path,
        default=None,
        help="refine align npz with R/floorz/scale (default: WORKDIR/final_align.npz)",
    )
    ap.add_argument(
        "--collider-npz",
        type=Path,
        default=None,
        help="collider V/F npz from video2sim.scene_prep (default: WORKDIR/collider.npz)",
    )
    ap.add_argument("--robot", type=Path, help="optional robot USD to reference")
    ap.add_argument(
        "--dome-intensity",
        type=float,
        default=DEFAULT_DOME_INTENSITY,
        help="dome light intensity; 1200+ overexposes the NuRec "
        f"splat to white blur (default: "
        f"{DEFAULT_DOME_INTENSITY:g})",
    )
    ap.add_argument(
        "--save-usd",
        type=Path,
        default=None,
        help="output USD path (default: WORKDIR/scene/scene.usd)",
    )
    ap.add_argument(
        "--gui",
        action="store_true",
        help="open the Isaac GUI and keep it running (default: headless scene-save-only)",
    )
    args = ap.parse_args(argv)

    usdz = args.usdz if args.usdz is not None else args.workdir / "export" / "scene.usdz"
    align_npz = args.align_npz if args.align_npz is not None else args.workdir / "final_align.npz"
    collider_npz = (
        args.collider_npz if args.collider_npz is not None else args.workdir / "collider.npz"
    )
    save_usd = args.save_usd if args.save_usd is not None else args.workdir / "scene" / "scene.usd"

    build_scene(
        usdz,
        align_npz,
        collider_npz,
        args.robot,
        save_usd,
        dome_intensity=args.dome_intensity,
        gui=args.gui,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
