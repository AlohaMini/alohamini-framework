# AlohaMini Raspberry Pi Host

树莓派端提供电机、底盘、升降机构与相机服务。使用 64 位 ARM Linux 和 Conda。PC 端安装、标定与控制流程见[使用手册](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md)。

## 首次安装

在仓库根目录执行。安装过程不会启动电机。

```bash
bash install.sh
conda activate alohamini_host
alohamini env check
alohamini paths
```

已有 `alohamini_host` 环境时，先停止 Host 和其他使用该环境的进程，在新仓库重新绑定源码。

```bash
conda activate alohamini_host
python -m pip install --no-deps --no-build-isolation -e '.[host]'
alohamini env check
```

## 设备与启动

首次使用请按使用手册配置设备权限、USB 别名并完成标定。Host 停止时可用 `alohamini find-port`、`alohamini find-cameras opencv` 排查设备。串口与相机工具在 `examples/debug/`。

**启动会使能舵机并执行升降触底回零。请先支撑双臂，清空升降下降路径。停止或断电前也应支撑可能下落的部件。** 仅在可信网络中使用。将示例型号替换为实际机型。

```bash
alohamini host --robot_model alohamini2pro
```

无相机时在命令末尾加 `--cameras`。另开终端并激活同一环境后，可用 `alohamini inspect` 只读查看本机状态。

## 更新

先停止 Host。保留设备标定和配置文件在工作目录中，使用 `alohamini paths` 查看路径。

```bash
git pull --ff-only
conda activate alohamini_host
alohamini env check
```

依赖不一致时运行 `alohamini env sync`，再执行 `python env/verify_host.py`。更新后重新启动 Host。PC 和树莓派的完整源码摘要可以不同，控制代码差异仍会告警。

本分支从 [main](https://github.com/AlohaMini/alohamini-framework/tree/main) 自动生成。运行 `git log -1` 查看来源提交，代码修改请提交到主线。
