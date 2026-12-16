# Video reconstruction

**English** | [简体中文](README.zh-CN.md)

On Linux, install FFmpeg and FFprobe. LingBot-Map 2.0 requires a CUDA GPU with BF16 support. For a standalone installation, run these commands from the repository root using an unused environment directory.

```bash
python3.12 -m venv ~/.venvs/alohamini-video2sim
source ~/.venvs/alohamini-video2sim/bin/activate
python -m pip install -e ./simulation/video2sim
```

For a new environment shared with EmbodiChain, add `-e ./simulation/video2sim` to the same `pip install` command in the [EmbodiChain setup](../../docs/install.md#4-simulation). Both tools can use the standard `open3d==0.19.0` package. If this is the only Open3D distribution in your existing environment, activate it and run just the last command above. If it contains `open3d-cpu` or another Open3D version, use the standalone installation.

Install [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) and its FlashInfer dependencies in that environment. Download `model_weights.pt` and `config.json` from the [Base Streaming checkpoint](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming) into the same directory. The published weights are licensed CC BY-NC 4.0.

## Generate a collider

```bash
alohamini-video2sim run room.mp4 --workdir runs/room \
  --lingbot-model /path/to/base-streaming/model_weights.pt
```

The pipeline extracts 8 frames/s by default. Capture at least eight frames with the Base Streaming checkpoint. Keep the camera upright, move through the scene and include views of the floor. For a tilted camera, set `stage_args.refine.world-up` to the known up vector in reconstruction coordinates. The work directory contains the floor-aligned mesh `final_mesh.ply`, the alignment transform `final_align.npz` and the static collider `collider.npz` with vertices `V` and triangle indices `F`.

For portrait video, add `--orientation portrait` to the Map 2.0 command. Use `--orientation landscape` for landscape input. This orders the configured long and short sides to match the selected orientation. Omitting the option uses the configured dimensions.

For a lower resolution with KV offloading, add `--config simulation/video2sim/configs/default.yaml`. With a wheel installation, locate the same YAML with `python -c "from importlib.resources import files; print(files('video2sim') / 'configs' / 'default.yaml')"`.

Metric scale is estimated from a detected ceiling (default 2.4 m) or assumed camera height (1.35 m). To use a measured median camera height, set `stage_args.refine.camera-height` in the YAML, in metres. Check dimensions against a known distance before using the collider for quantitative work.

Repeat the same command to resume completed stages. Use a separate work directory for a different video. To recompute changed settings, use `--force --from STAGE`. To use an external Map 2.0 checkout pass `--lingbot-repo PATH`. The legacy Map 1 fork requires `--lingbot-backend v1`, its checkpoint, and its checkout containing `scripts/predict_stream.py`.

## Optional Isaac Sim scene

### Open and inspect a saved scene

In Isaac Sim, enable `omni.usd.schema.omni_nurec_types`, then use **File → Open** to open `scene/scene.usd` from the reconstruction work directory.

Use fixed landmarks to match the viewport to several frames from the source video. Compare object outlines and colors, then orbit the objects to check partly occluded surfaces for holes or smearing.

To move the scene to another machine, copy `scene/scene.usd` and `export/scene.usdz` with the same relative layout. If you added a robot, include its USD and referenced assets at their relative paths.

### Build a scene

Install PyCOLMAP, SciPy and CUDA-enabled gsplat (tested with 1.5.3) in the geometry environment. The NuRec export interpreter needs PyTorch, OpenUSD, NumPy, msgpack, plyfile and NVIDIA NCore. The viewer uses Isaac Sim with its license configured.

Save the path to your [3DGRUT checkout](https://github.com/nv-tlabs/3dgrut/tree/dfd3d54c8c612003fb7948443edf7778f2bcd5ec) in `room-visuals.yaml`.

```yaml
stage_args:
  export:
    threedgrut-root: /path/to/3dgrut
```

After generating the collider, reuse its work directory. The `to_colmap` stage writes LingBot's predicted camera poses and intrinsics together with the fused point cloud in COLMAP format. The command below uses these to initialize Gaussian training, exports the model to NuRec and opens the scene. Replace the interpreter paths with your installations.

```bash
alohamini-video2sim run --workdir runs/room --from to_colmap --gui \
  --config room-visuals.yaml --nurec-python /path/to/nurec/bin/python \
  --isaac-python /path/to/isaac-sim/python.sh
```

To save the USD without opening a window, replace `--gui` with `--until scene`. An OpenUSD interpreter (`usd-core`) also supports this step. Add `--robot /path/to/robot.usd` to reference a robot.

### Rebuild a scene

The `scene` stage uses `final_align.npz`, `collider.npz` and `export/scene.usdz` in the build work directory to replace `scene/scene.usd`. If you have added cameras or edited this file, save a copy under another name in the same directory before rebuilding.

```bash
alohamini-video2sim run --workdir runs/room --from scene --gui \
  --isaac-python /path/to/isaac-sim/python.sh
```

Reuse any `--robot` path or `stage_args.scene` settings from the original build. Add `--force` when changing the scene interpreter or its settings.

## Tests

```bash
python -m pip install -e './simulation/video2sim[test]'
python -m pytest -q simulation/video2sim/tests
```
