# Video reconstruction

Reconstruct a floor-aligned mesh and a static collider from a video on Linux. Install FFmpeg and FFprobe, then install the package in a BF16 CUDA environment from the repository root.

```bash
python -m pip install -e ./simulation/video2sim
```

Install [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) and its FlashInfer dependencies in that environment. Download `model_weights.pt` and `config.json` from the [Base Streaming checkpoint](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming) into the same directory. The published weights are licensed CC BY-NC 4.0.

## Generate a collider

```bash
alohamini-video2sim run room.mp4 --workdir runs/room \
  --lingbot-model /path/to/base-streaming/model_weights.pt
```

The default pipeline extracts 8 frames/s, predicts depth and camera poses with Map 2.0, fuses RGB-D with Open3D, aligns the mesh, and writes `final_mesh.ply`, `final_align.npz` and `collider.npz`. The collider contains vertices `V` and triangle indices `F`. Record at least eight extracted frames, include the floor, and move the camera through the scene while keeping the image upright. For a tilted or rolled camera, supply the known up vector in reconstruction coordinates as `stage_args.refine.world-up: [x, y, z]`. Pass `--config simulation/video2sim/configs/default.yaml` for a lower-resolution run with KV offloading.

Metric scale is estimated from a detected ceiling (default 2.4 m) or assumed camera height (1.35 m). To use a measured median camera height, set `stage_args.refine.camera-height` in the YAML, in metres. Check dimensions against a known distance before using the collider for quantitative work.

Repeat the same command to resume completed stages. Use a separate work directory for a different video. To recompute changed settings, use `--force --from STAGE`. To use an external Map 2.0 checkout pass `--lingbot-repo PATH`. The legacy Map 1 fork requires `--lingbot-backend v1`, its checkpoint, and its checkout containing `scripts/predict_stream.py`.

## Optional Isaac Sim scene

After generating the collider, run the visual stages with `--from to_colmap --until scene` in the same work directory. Install PyCOLMAP, SciPy, and CUDA-enabled gsplat (tested with 1.5.3) in the geometry environment. Set `stage_args.export.threedgrut-root` to a [3DGRUT checkout](https://github.com/nv-tlabs/3dgrut/tree/dfd3d54c8c612003fb7948443edf7778f2bcd5ec) and use `--nurec-python` and `--isaac-python` for their respective environments. The NuRec interpreter needs PyTorch, OpenUSD, NumPy, msgpack, plyfile and NVIDIA NCore. A headless USD scene can be written with OpenUSD (`usd-core`). Rendering a NuRec scene requires Isaac Sim and its license setup. Use `--robot /path/to/robot.usd` to add a robot. The result is `scene/scene.usd`.

## Tests

```bash
python -m pip install -e './simulation/video2sim[test]'
python -m pytest -q simulation/video2sim/tests
```
