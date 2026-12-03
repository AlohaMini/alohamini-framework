# Video-to-simulation reconstruction

Reconstruct a room surface from a video with LingBot-Map 2.0. The runner extracts frames, estimates depth and camera poses, fuses the aligned RGB-D observations with Open3D TSDF, and refines the resulting mesh. The same predictions can initialize Gaussian splat training for an Isaac Sim scene.

## Geometry setup

Install FFmpeg and set up [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) in a Python environment with CUDA and BF16 support. Download `model_weights.pt` and its matching `config.json` from the [Base Streaming checkpoint](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming) into the same directory. The model needs at least eight extracted frames.

Install the geometry dependencies in that environment. Open3D 0.19.0 supports the float depth format used by the TSDF stage.

```bash
python -m pip install open3d-cpu==0.19.0 numpy pillow pyyaml
```

## Reconstruct a collision mesh

From the framework repository root, enter the module directory and run the geometry stages.

```bash
cd simulation/video2sim
python -m video2sim run /path/to/room.mp4 \
  --workdir runs/room-map2 \
  --lingbot-backend v2 \
  --lingbot-repo /path/to/lingbot-map-v2 \
  --lingbot-model /path/to/base-streaming/model_weights.pt \
  --until refine
python -m video2sim.scene_prep --workdir runs/room-map2 --tris 300000
```

If the model is already installed in the active Python environment, `--lingbot-repo` is optional. Pass `--config configs/default.yaml` to run Map 2.0 with the included lower-memory settings. Use a new work directory for each video or model configuration so resumed stages use matching inputs.

| Output | Contents |
| --- | --- |
| `lingbot/map2/` | Depth, camera intrinsics and poses, and the cropped RGB frames used for fusion |
| `final_mesh.ply` | Floor-aligned triangle mesh |
| `final_align.npz` | Alignment transform for the corresponding splat |
| `collider.npz` | Decimated vertices `V` and triangle indices `F` in the mesh coordinate frame |

## Optional Isaac Sim scene

After geometry, resume with `--workdir runs/room-map2 --lingbot-backend v2 --from to_colmap --until scene`. The `to_colmap` and `train` stages require PyCOLMAP, SciPy, and CUDA-enabled gsplat. NuRec export uses a [3DGRUT checkout](https://github.com/nv-tlabs/3dgrut) and its export dependencies. Set `stage_args.export.threedgrut-root` in the runner YAML and pass `--nurec-python` and `--isaac-python` for separate environments. Supply `--robot /path/to/robot.usd` to add a robot reference. The scene stage writes `scene/scene.usd`.

## Tests

With the test and geometry dependencies installed, run `python -m pytest tests -q` from this directory. The tests use synthetic data and run without model weights.
