# Raspberry Pi Host 发布

`main` 保存源码与发布模板。`pi-release` 只保存可直接安装的 Host 文件，拥有独立、连续的提交历史。每次发布的提交消息记录对应的主线提交。

## 发布条件

主线推送触发 [Raspberry Pi Host](../.github/workflows/pi-release.yml)。生成目录与现有分支相同时，跳过安装和发布。内容变化时，在 Linux ARM64 上安装并验证 Host。发布任务重新生成文件，确认与通过测试的 Git 树一致、主线未前移后，才快进更新分支。发布成功后，工作流使用仓库密钥 `CNB_TOKEN` 将 GitHub 的 `pi-release` 快进推送到 [CNB](https://cnb.cool/emoera/Alohamini_software)，并核对两端的提交号。树莓派默认从 CNB 拉取。拉取请求只验证。需要重试时，在 GitHub Actions 中从 `main` 手动运行该工作流。

## 本地检查

使用 Python 3.12，在主仓库根目录执行。新增文件需先纳入 Git。

```bash
out=$(mktemp -d)
python scripts/build_pi_release.py "$out/host"
cd "$out/host"
PYTHONPATH=src python -m alohamini --help
python env/dependencies.py check
```

控制代码范围取自 `src/alohamini/software_version.py`，其他工具和模型资源由 `scripts/build_pi_release.py` 选择。修改设备命令时更新 `src/alohamini/host_cli.py`，发布专用入口、环境检查与安装说明在 `deploy/pi-release/`。请在主线修改并重新发布，避免直接在发布分支编辑。

树莓派安装与更新见[安装说明](../docs/zh-CN/install.md#2-树莓派)。
