# 视频场景重建

[English](README.md) | **简体中文**

在 Linux 上安装 FFmpeg 和 FFprobe。LingBot-Map 2.0 需要支持 BF16 的 CUDA 显卡。单独安装重建工具时，在仓库根目录执行以下命令，选择一个未使用的环境目录。

```bash
python3.12 -m venv ~/.venvs/alohamini-video2sim
source ~/.venvs/alohamini-video2sim/bin/activate
python -m pip install -e ./simulation/video2sim
```

若要新建与 EmbodiChain 共用的环境，在 [EmbodiChain 安装步骤](../../docs/zh-CN/install.md#4-仿真)的同一条 `pip install` 命令中加上 `-e ./simulation/video2sim`，两者可共用标准包 `open3d==0.19.0`。若已有环境只装了这一种 Open3D 包，激活后只需执行上面的最后一行。若装有 `open3d-cpu` 或其他 Open3D 版本，请按上例独立安装。

在同一环境安装 [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) 及其 FlashInfer 依赖。将 [Base Streaming 权重](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)中的 `model_weights.pt` 和 `config.json` 下载到同一目录。公开权重采用 CC BY-NC 4.0 许可。

## 生成碰撞体

```bash
alohamini-video2sim run room.mp4 --workdir runs/room \
  --lingbot-model /path/to/base-streaming/model_weights.pt
```

默认每秒抽取 8 帧。拍摄时保持相机正立，在场景中移动并拍到地面，抽取的画面至少要有 8 帧。倾斜拍摄时，可将重建坐标系中已知的向上方向填入 `stage_args.refine.world-up`。工作目录中的 `final_mesh.ply` 是对齐地面的网格，`final_align.npz` 保存对齐变换，`collider.npz` 保存静态碰撞体的顶点 `V` 和三角形索引 `F`。

Map 2.0 的竖屏视频可加 `--orientation portrait`，横屏可用 `--orientation landscape`。该选项按方向排列模型输入的宽高，保留配置中的长边和短边。省略时沿用原尺寸。

需要降低分辨率并卸载 KV 缓存时，加上 `--config simulation/video2sim/configs/default.yaml`。通过 wheel 安装时，可用 `python -c "from importlib.resources import files; print(files('video2sim') / 'configs' / 'default.yaml')"` 查询示例路径。

尺度按检测到的天花板高度估算（默认 2.4 米），也可按相机离地高度估算（默认 1.35 米）。若已测量相机离地高度的中位数，可在 YAML 的 `stage_args.refine.camera-height` 中填写米数。做定量仿真前，请用已知距离核对模型尺寸。

重复同一命令会复用已完成的阶段。每段视频使用单独的工作目录。修改配置后，用 `--force --from 阶段名` 从受影响的阶段重新运行。可用 `--lingbot-repo PATH` 指定本机的 Map 2.0 源码。旧版 Map 1 需要 `--lingbot-backend v1`、对应权重和包含 `scripts/predict_stream.py` 的源码目录。

## 在 Isaac Sim 中查看

### 打开并检查已保存的场景

在 Isaac Sim 中启用 `omni.usd.schema.omni_nurec_types` 扩展，通过 **File → Open** 打开重建工作目录中的 `scene/scene.usd`。

从原视频选取几个不同视角的画面，以固定物体为参照，将视口调到相近位置，对照物体轮廓和颜色。再绕到物体另一侧，检查原先被遮挡的表面有无空洞或模糊。

移到另一台机器时，一起复制 `scene/scene.usd` 和 `export/scene.usdz`，保留两个文件的相对位置。如已加入机器人，还需按原相对路径复制机器人 USD 和它引用的资源。

### 生成场景

在几何重建环境安装 PyCOLMAP、SciPy 和支持 CUDA 的 gsplat（已验证 1.5.3）。NuRec 导出环境需要 PyTorch、OpenUSD、NumPy、msgpack、plyfile 和 NVIDIA NCore。查看场景使用已配置许可的 Isaac Sim。

将本地 [3DGRUT 源码目录](https://github.com/nv-tlabs/3dgrut/tree/dfd3d54c8c612003fb7948443edf7778f2bcd5ec)的路径写入 `room-visuals.yaml`。

```yaml
stage_args:
  export:
    threedgrut-root: /path/to/3dgrut
```

生成碰撞体后，沿用同一工作目录。`to_colmap` 将 LingBot 预测的相机位姿、内参和融合得到的点云写成 COLMAP 格式。以下命令用这些数据初始化高斯训练，随后导出 NuRec 并打开场景。请替换为各自的解释器路径。

```bash
alohamini-video2sim run --workdir runs/room --from to_colmap --gui \
  --config room-visuals.yaml --nurec-python /path/to/nurec/bin/python \
  --isaac-python /path/to/isaac-sim/python.sh
```

只保存 USD 时，将 `--gui` 替换为 `--until scene`。这一步也可以使用装有 OpenUSD（`usd-core`）的解释器。如需加入机器人，添加 `--robot /path/to/robot.usd`。

### 重新组装场景

`scene` 阶段使用原工作目录中的 `final_align.npz`、`collider.npz` 和 `export/scene.usdz` 重新生成并替换 `scene/scene.usd`。如果在该文件中添加过相机或做过其他编辑，重新组装前请在同一目录另存一份。

```bash
alohamini-video2sim run --workdir runs/room --from scene --gui \
  --isaac-python /path/to/isaac-sim/python.sh
```

如生成时指定了 `--robot` 或配置了 `stage_args.scene`，重新组装时沿用这些设置。更换场景解释器或修改场景参数时，加上 `--force`。

## 测试

```bash
python -m pip install -e './simulation/video2sim[test]'
python -m pytest -q simulation/video2sim/tests
```
