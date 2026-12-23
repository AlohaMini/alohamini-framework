# 客户端接口参考

[English](../host-protocol.md) | **简体中文**

`alohamini.client.HostClient` 读取状态和图像、发送具名运动目标。命令行只读查询使用 `alohamini inspect`。

本文是 Host 底层通信协议、坐标系、共享运行时限速／容差默认值以及错误语义的单一真值参考，统一服务于自定义 Python 客户端、ROS 2、策略评估与[机器人智能体](agents.md)。日常遥操、数采和评估见[使用手册](alohamini.md)与[训练与部署](training.md)。

## 坐标系、运行时原语与默认限值

全部平台原生接口（`HostClient`、`alohamini.runtime`、ROS 2 与原生智能体后端）统一采用 REP-103 **`base_link`** 坐标系：**+X 向前、+Y 向左、+Z 向上**，单位为米和度（Fast-RUA 内部自动转换到其预训练坐标系）。

AlohaMini 为轻量低功率桌面／移动机器人，在操作员现场监护下运行。默认仅只读查询；显式开启运动即代表操作员已完成本次会话的一次性现场授权，树莓派 Host 底层持续执行关节软限位、过流／力矩保护与 2 s 通信看门狗。在运动段结束或等待间隙，`HostControlSession` 通过 `IDLE_LEASE`（`{"control.idle": 1}`）交回受监护空闲态，异常时自动触发停机保护。

高层 Python 控制器共用 `alohamini.runtime.host_motion` 中的同一套控制原语（`HostControlSession`、`execute_joint_trajectory`、`execute_lift_move`、`execute_base_motion`），并统一引用 `alohamini.runtime.control_defaults` 中的单一真值常量（同时被 `RobotCommands` 与 `TCPTrackingConfig` 复用）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| 控制频率（`CONTROL_FPS`） | `30 Hz`（`1/30 s`） | 插值下发频率与等待步长 |
| 机械臂关节／TCP 线速度上限 | `1.5 rad/s` / `0.2 m/s` | `MAX_JOINT_VELOCITY_RAD_S`、`MAX_TCP_LINEAR_VELOCITY_M_S` |
| 单拍关节／TCP 步长保护 | `0.20 rad` / `0.05 m` | `HostControlSession` 中的 `MAX_JOINT_STEP_RAD`、`MAX_TCP_STEP_M` |
| 机械臂跟踪误差／到位容差 | `0.35 rad` / `0.03 rad` | `ARM_TRACKING_ERROR_RAD`、`ARM_GOAL_TOLERANCE_RAD` |
| 机械臂／夹爪边界裕度 | `2.0°` 机械臂指令内缩（夹爪 `0°`） / `±2.0°` 反馈容差 | `joint_spec.json` 中的 `command_inset_deg`（仅机械臂）与 `feedback_tolerance_deg`（机械臂与夹爪）；小幅外侧测量抖动经投影处理，不篡改原始读数 |
| 升降速度／到位容差 | `0.04 m/s` / `0.003 m`（`3 mm`） | `LIFT_SPEED_M_S`、`LIFT_GOAL_TOLERANCE_M`；回零边界 `±1 mm` 抖动经 `project_lift_feedback` 投影 |
| 交互式底盘速度上限 | `±0.25 m/s`（x/y）、`±75 deg/s`（theta） | `MAX_BASE_XY_M_S`、`MAX_BASE_THETA_DEG_S`（源自 `BASE_SPEED_LEVELS[-1]`）；`execute_base_motion` 结束前强制确认零速停帧再移交 `IDLE_LEASE` |
| 策略底盘速度上限 | `±0.5 m/s`（x/y）、`±120 deg/s`（theta） | `HostControlSession` 中的 `POLICY_MAX_BASE_XY_M_S`、`POLICY_MAX_BASE_THETA_DEG_S` |
| 命令确认／空闲确认／到位宽限超时 | `0.5 s` / `1.0 s` / `1.0 s` | `COMMAND_CONFIRM_TIMEOUT_S`、`IDLE_ACK_TIMEOUT_S`、`GOAL_TIME_TOLERANCE_S` |
| Host 看门狗超时 | `2.0 s` | 树莓派 Host 底层强制执行，仅有效硬件写入可续期 |

## 机器人描述

```python
from alohamini.model import get_robot_model

model = get_robot_model("alohamini2pro")
physical_xml = model.description_xml("collision")
planning_xml = model.description_xml("planning")
```

`description_xml()` 返回 ROS XML，`description_tree()` 返回可独立修改的元素树。`planning` 和 `kinematic` 视图使用这两个接口读取；`description_path()` 仅用于真实源文件。`description_names` 列出可用描述。更新模型资产后重启相关进程。

## Python 读取

将地址和型号换成实际配置；树莓派启动方式见[使用手册](alohamini.md)。

```python
from alohamini.client import HostClient, wait_for_cameras

with HostClient("robot-host", expected_model="alohamini2pro") as robot:
    snapshot = robot.read()
    print(snapshot.robot_model)
    print(snapshot.payload["_safety"])

    snapshot = wait_for_cameras(robot, ["forward"], timeout_s=1.0)
    forward_jpeg = snapshot.images["forward"]
```

`wait_for_cameras()` 等待一次响应包含全部指定相机的首帧。`read(include_images=True)` 直接返回本次响应，图像可能为空。

## 请求与响应

客户端为 DEALER，Host 为 ROUTER，默认 TCP 端口为 5556。

- 状态请求：一个以 `:state` 结尾的唯一 token。
- 含图像请求：一个以 `:full` 结尾的唯一 token。
- 录制图像请求：`<请求 ID>:<episode UUID>:record`，使用独立的有界相机游标。
- DEALER 收到的响应：`[token, state_json, camera_name, jpeg, ...]`。
- ROUTER 的客户端 identity 属于路由信封，不是 DEALER 响应内容。
- 状态请求必须只返回 token 和 JSON，且 `_images=[]`。
- 图像名字与次序必须和 JSON 的 `_images` 完全一致。

默认至多 3 个在途请求，`request_window` 范围为 1–16。较新的匹配响应取代更早的未答复请求。超时清除在途请求，保留连接和已验证的控制上下文；协议错误关闭连接。两者均不返回缓存状态。

录制开始调用 `set_recording_cameras(True)`，随后用 `read(include_images=True)` 读取有界队列中的图像组。每次启用生成新的 episode UUID，录制图像限制为一个在途请求。`_camera_buffer.pending=true` 表示图像组未齐备；结束后调用 `set_recording_cameras(False)`。

## 命令

`send_command(targets, based_on=snapshot)` 使用 PUSH 连接 Host 的 5555 端口。必须显式配置 `expected_model`，控制循环开始前调用 `connect_control()` 建立状态和动作连接；不向缺少会话/epoch 信息的 Host 发送匿名命令。

- `targets` 是非空映射，允许该型号的机械臂 `*.pos`、`x.vel`、`y.vel`、`theta.vel`、`lift_axis.height_mm` 和 `lift_axis.stop`。数值必须有限；客户端不补齐未指定轴，不提供升降原始速度旁路。
- Host 接收 ZMQ 命令时，将省略的底盘速度轴置零；只发手臂目标也会停止之前的底盘运动。省略的手臂／升降目标保持原目标。
- `lift_axis.stop=1` 仅停止升降，与高度目标互斥。Host 先发送零速度，等待至少 100 ms，再以此后采集的本机高度反馈保持位置；没有有效高度参考时只停止，不创建参考。须结合后续反馈确认静止。
- 关节位置沿用 Host 标定与归一化；底盘 x/y 为 m/s、theta 为 deg/s，升降目标为 mm。ROS 接口的单位转换见 [ROS2](ros2.md)。
- JSON 包含目标及 `_command`，后者携带 `client_id`、单调递增 `sequence`、`host_session_id`、`control_epoch`。
- 命令绑定 `based_on` 快照的会话与控制权；epoch 改变后须使用新快照。自身看门狗释放可恢复，Host 重启或其他客户端接管不可直接恢复旧动作。
- 目标完整校验后发送；连接不可用时不缓存离线目标，也不自动重发。
- 返回的 `CommandIdentity` 表示消息已排入通信队列，不是 Host 接受或电机执行回执。后续目标可能覆盖尚未发送的目标。
- 通道暂时不可写时立即返回 `None`，保留连接；本次目标未发送，不应记录为已发送动作。下一周期根据新状态生成目标，不重发旧目标。

动作发送非阻塞，状态读取由 `timeout_s` 限制等待。超过 Host 看门狗时长仍无有效反馈时，`send_command()` 返回 `None`；短暂超时不会立即禁发。应用负责策略队列管理，Host 负责硬件保护和命令准入。

Host 看门狗超时为 2 秒。只有完成硬件写入的有效命令可续期；无效、重复或非当前控制者的命令不续期，写入异常进入故障处理。

`close()` 丢弃未发送消息并关闭连接，不隐式发送位置目标、失能或回零；断开控制者后的停止由 Host watchdog 负责。

## 状态与单位

`snapshot.payload` 保留响应字段，包括未知扩展字段：

| 字段 | 含义 |
| --- | --- |
| `_robot_metadata` | `schema_version=1`、型号、标定映射元数据和启用的相机 |
| `_host_timing` | Host 提供的采样时间及其时钟域 |
| `_safety` | Host 保护、命令来源、控制权和会话信息 |
| `_motor_feedback` | 可选电机反馈，可能只有部分字段 |
| `_software` | 可选软件标识，包含 `schema_version=1`、安装版本、Python 源码 SHA256 以及可用的 Git 提交和分支名 |
| `*.pos` | 现有 Host 的关节位置值，单位由相应电机的 normalization 决定 |
| `lift_axis.height_mm` | 现有 Host 的升降高度，毫米 |
| `lift_axis.homed` | 连续编码器高度参考是否有效；不表示存在高度传感器或下限位开关 |
| `lift_axis.raw_tick` | 当前单圈编码器读数；参考无效时省略 |
| `lift_axis.extended_ticks`、`lift_axis.zero_extended_ticks` | 同一 Host 跟踪器的连续计数与零高度计数；参考无效时省略 |
| `lift_axis.reference_sequence` | 本次 Host 会话内建立高度参考的次数；重新建立参考后递增 |

使用 `_motor_feedback` 前检查版本、读取时间和有效值，缺失字段不补零。

`_safety` 中的关键诊断字段包括 `phase`、`fault`、`current_trip`、`feedback_valid`、`control_owner`、`control_epoch`、`watchdog_active`、`joint_holds`、`gripper_holds`、`currents_ma` 与 `lift_reference_valid`。当 `_motor_feedback` 报告非零飞特 STS `packet_error` 位掩码时，各位含义如下：

| 位掩码 | 含义 |
| --- | --- |
| `0x01` | 输入电压异常（供电电压超出舵机设定范围） |
| `0x02` | 角度限位异常 |
| `0x04` | 过温异常 |
| `0x08` | 过流（OverEle）异常 |
| `0x20` | 过载异常 |

`client.software_version` 返回包含 `pc`、`host` 和 `status` 的独立副本。仅根据 Python 源码摘要判断 `matching` 或 `different`，缺少摘要时为 `unconfirmed`。首次收到响应前、读取超时、连接失效或调用 `close()` 后，状态为 `unconfirmed`，`host` 为 `None`。下一次成功读取会刷新结果。更新代码后请重启对应进程以刷新本地版本信息。

控制权限沿用 `_safety.version=1`。版本缺失或不支持时，客户端可读取状态，但不能发送控制命令。两端均提供 `_software.control_sha256` 时，客户端单独比较硬件、运行时、标定、模型加载与协议等 Python 源码。控制代码差异会告警，仅训练或策略源码变化只影响 `status`。摘要不包含机型资产和现场标定数据，不授予控制权限。旧端缺少控制摘要时沿用完整源码检查。

升降机构参数位于 `_robot_metadata.lift_axis`：`ticks_per_revolution`、`lead_mm_per_revolution`（已含传动比）和 `direction_sign`。高度满足 `height_mm = direction_sign × (extended_ticks - zero_extended_ticks) × lead_mm_per_revolution / ticks_per_revolution`。连续计数只在同一 Host 会话、同一有效参考内使用；采样工具应检查 `reference_sequence`，不能跨重连拼接。

`round_trip_s` 为客户端请求往返耗时。PC 与 Host 单调时间不能直接相减；Host 重启后须另建时间序列。

## 错误与资源边界

### 客户端与通信层错误

`ProtocolError` 表示协议错误；`ModelMismatchError` 表示型号不符；`ResponseTimeoutError` 表示超时；`alohamini.errors.ConnectionError` 表示传输错误；`CommandRejectedError` 表示客户端当前条件不允许发送。读取错误不返回上一帧。

### `HostControlSession` 运行时错误

`alohamini.runtime.host_motion` 严格区分“未动即拒”与“运动中断”：

| 异常类型 | 含义 | 处理语义 |
| --- | --- | --- |
| `ValueError`、`TypeError` | 参数无效或目标越界（**尚未排队发送任何命令**） | 未发生物理运动，调整参数后即可重试 |
| `PermissionError` | 调用方写门控（`ensure_writable`）拒绝写入 | 未发生物理运动；确认授权后开启写权限 |
| `TimeoutError` | 已排队命令或空闲移交未在超时内得到 Host 确认 | `HostControlSession` 自动下发停机保护；继续前须重新检查状态与链路 |
| `RuntimeError` | 反馈过期、Host 会话／标定／升降参考变化、跟踪失败，或**已发命令后**触发的校验失败（`Host motion interrupted`） | `HostControlSession` 自动下发停机保护，绝不误报为未动拒识 |

高层智能体、沙箱代码单元与 MCP 工具错误封装见[机器人智能体](agents.md#工具与-mcp-错误语义)。

### 资源边界

重复 JSON 键、非有限数值、不支持的机器人元数据版本和不一致的图像信封会被拒绝。JSON 最大 1 MiB，单帧最大 8 MiB，一次响应最大 32 MiB、最多 16 个相机。JPEG 以字节返回，客户端不解码或验证图像像素。

一个客户端对象只在一个线程中使用，结束时调用 `close()` 或使用 `with`。超时限制针对网络请求，不是实时调度保证。当前连接支持 IPv4 地址或主机名，应只用于可信网络；该协议没有身份认证或加密。

## Python 策略评估

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro \
  --policy my_policy:load --episode_time 30
```

`my_policy:load` 是开发者可导入模块中的无参数工厂函数，不是模型目录。
返回对象提供：

- `robot_metadata`：训练数据记录的型号、标定与升降参数，不应以启动时读取的配置代替。
- `reset()`：清空策略历史、动作队列和预处理器状态；每回合调用一次。
- `select_action(snapshot)`：接收 `HostSnapshot`，返回全部机械臂 `*.pos`、底盘三轴速度和升降高度的 `{字段名: Python float}`。沿用上述 Host 单位，不接受无字段名的向量或末端增量。

策略负责模型加载、图像解码、预后处理和输出坐标转换。示例见 `examples/learning/custom_policy.py`。

默认一回合、60 秒、30 Hz；`--num_episodes`、`--reset_time` 设置回合数和复位时间。`--dataset 名称 --task "任务"` 保存输入、已提交请求和实际采样时间；实际频率受推理耗时限制。

策略返回有限的具名目标。Host 按标定将普通归一化关节限制到 `[-100,100]`、夹爪限制到 `[0,100]`，并限制升降行程；degree 关节越界会被拒绝。评估记录保留原始提交值。

评估帧的 `action`／`requested_action` 保存实际提交的请求（包括可能越界的归一化值），并在 safety sidecar 中标记 `action_semantics="host_request_v1"`。`policy_action` 保存固定维度覆盖之前的预测。这些字段不表示执行确认；本帧的 `_safety` 是发命令之前的反馈，须用后续反馈的完整命令身份匹配 `accepted_targets`，不能直接当作当前请求的结果。训练读取不会自动把请求改成接受目标。

评估使用 Host 已开启的相机。关节保护或持续失联时暂停，恢复后清空旧策略缓存并继续；Host 重启、其他客户端接管、标定或升降参考变化时结束。结束时在仍持有控制权的条件下请求位置保持和底盘归零。Host 看门狗在推理期间持续生效。

## 相机订阅（5557）

Host 开启相机时，在同一监听地址的 TCP 5557 提供独立发布通道。使用 ZMQ SUB 订阅 `camera/<相机名>`；消息为 `[topic, metadata_json, jpeg]`。`HostClient` 不订阅此通道。

- `schema_version=1`；`camera_name` 与 topic 一致，`encoding=jpeg`，`width/height` 为旋转后的图像尺寸。
- `host_session_id` 与 5556 状态中的 Host 会话一致；每路 `sequence` 在本次会话内递增。客户端应在会话改变时重置序号检查。
- `capture_monotonic_s` 标记相机读取完成，不是曝光时间；`capture_unix_ns` 由同机时钟对 `host_clock_reference` 换算。跨机器使用墙上时间前须同步系统时钟。
- JPEG 可直接用于 ROS `CompressedImage`。

启用深度后，`rgbd/forward_d435i` 按需发布 `[topic, metadata_json, jpeg, z16le_zlib]`。PC 对齐深度，`detect-3d` 丢弃时差超过 0.5 秒的帧。使用 `--publish` 向 `127.0.0.1:5558` 发布固定相机目标时，须有已验收的外参和采集前 40 ms 内的有效升降反馈。

订阅仅使用已开启的相机，不取得运动控制权，也不消耗数采游标。慢订阅者可能丢帧，不阻塞 Host 控制。`--profile_timing` 下的 `[HOST CAMERA STREAM avg ms/frame]` 单独报告订阅流的编码耗时。
