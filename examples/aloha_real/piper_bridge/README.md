# TailRL Piper 真机部署与接管手册

本文描述 building-block `basic` 模式在 AgileX ALOHA/Piper 四臂平台上的当前安全运行方式。所有命令均从 `openpi-RL` 仓库根目录执行，外部工作区和 Python 解释器只通过环境变量指定，因此复制仓库后不依赖原机器的绝对路径。

当前支持边界必须先明确：只验证过**右侧 POLICY -> HUMAN** 的人工跟随原型；本文所述的 policy server、GUI、ROS、bridge 和落盘链路尚未完成一次端到端真机验证。`HUMAN -> POLICY` 默认且必须保持禁用。首次上机应清空工作区、低风险慢动作、由一人操作急停并逐步验证，不能直接采正式 4×8 round。

## 1. 固定硬件身份与运行拓扑

内核分配的 `can0`、`can1` 等名称会在 USB 重插后变化，不能作为机械臂身份。仓库始终按 USB adapter serial 解析当前接口：

| 角色 | USB serial | 当前进程所有权 |
| --- | --- | --- |
| `master_left` | `0038002A5631511920313857` | right-only 阶段只解析、配置，不打开 |
| `master_right` | `0022002F5443571620393433` | standalone bridge 通过 `piper_sdk` 直接独占 |
| `puppet_left` | `001A00245631511920313857` | 仓库自带 supervised driver 独占 |
| `puppet_right` | `002200325443571620393433` | 仓库自带 supervised driver 独占 |
| auxiliary | `002D00285443571620393433` | 不属于四臂控制；配置脚本明确不修改 |

四个臂 adapter 均由外部 Piper 工作区的 `can_config_tailrl_four_arm.sh` 配置为 1 Mbps；auxiliary adapter 保持原状。每次 USB 重插后都重新运行 serial resolver，不要沿用上次看到的 CAN 名称。

命令和反馈拓扑如下：

```text
TailRL GUI/env --30 Hz policy target--> /tailrl/policy_target_left/right
                                           |
                                           v
                             standalone Piper bridge
                         (POLICY/HOLD/ALIGN/HUMAN, 100 Hz)
                                           |
                         sole physical command publisher
                                           v
                              /master/joint_left/right
                                           |
                                           v
       repository piper_bridge/puppet_driver.py, MoveJ 0x00
                                           |
                                           v
                    puppet arms + /puppet/joint_left/right feedback

master_right CAN -----------------> standalone bridge (direct piper_sdk;
                                    POLICY/RESET drive joints + gripper)
master_left CAN ------------------> not opened in right-only deployment
```

puppet launcher 会启动两个仓库自带的 Python 3.8 supervised driver。每侧在 SDK/CAN open 前核对 immutable USB serial 并持有 role lock；全 launcher 还持有双臂 stack lock。driver 只在真实 SDK `time_stamp` 前进时发布反馈，区分快速 joint/gripper 与慢速 status/low-speed 诊断，命令断流时锁存最新 fresh 实测 pose 做 HOLD，并在 SDK 写成功后发布带 session/sequence 的 ACK。它不会用 `rospy.now()` 把缓存伪装成新帧，也不会启动时把夹爪写成 0。master 不启动 ROS reader；bridge 直接拥有 active master CAN。

以下程序**严禁同时运行**：

- `start_ms_piper.launch` 或 `piper_start_ms_node.py`：这是 MIT/`0xAD` 路径，不是本方案使用的普通 MoveJ `0x00` slave。
- `start_tailrl_four_arm_readonly.launch` 或 `piper_tailrl_readonly_node.py`：会重复占用 master/puppet CAN。
- legacy `start_slave_aloha.launch` 或第二组 `piper_start_slave_node.py`。
- 任何向 `/master/joint_left` 或 `/master/joint_right` 发布命令的第二个 publisher。
- 旧的整套采集 launcher；它会同时启动 MIT arm stack。可复用其中的相机 launch，但不能复用它的 arm launch。

bridge 必须是两个 `/master/joint_*` 物理命令 topic 的唯一 publisher，每个 topic 必须恰有一个对应的 `tailrl_puppet_left/right` subscriber；feedback、health、ACK 也必须各自只有同一个 driver publisher。运行期也不要同时使用 `candump`、`cansend` 或其他直接打开这四个 CAN 的程序。

## 2. 每个终端的环境变量

先 `cd` 到复制或 clone 后的仓库根目录，再执行以下公共设置。这里刻意不依赖 `.git`，因此直接复制整个目录到 AgileX 后也能使用。`PIPER_ROS_WORKSPACE` 指向部署机上的 `Piper_ros_tailrl-ros-noetic`，`CAMERA_ROS_WORKSPACE` 指向包含 `astra_camera/multi_camera.launch` 的 catkin 工作区。两个 Python 必须分开：`OPENPI_PYTHON` 是仓库的 Python >=3.11 venv，用于 openpi server 和 GUI；该 venv 还必须安装 `PyQt5`、`rospkg`，并在 source ROS/overlay 后能够 import `cv_bridge`、`rospy`。`PIPER_BRIDGE_PYTHON` 则必须是包含 `piper_sdk` 的 ROS Noetic Python 3.8 环境（部署机现有的 `aloha` conda 环境属于这一类），不能用它运行要求 Python >=3.11 的 openpi。`PIPER_DEPLOY_PYTHON` 使用同一个 Python 3.8 解释器，puppet launcher 会用它直接启动两个仓库 driver，不依赖 shebang 或外部 slave 脚本。

```bash
# 先手动 cd 到复制或 clone 后的 openpi-RL 根目录。
export OPENPI_RL_ROOT="$PWD"
test -f "$OPENPI_RL_ROOT/pyproject.toml"
test -f "$OPENPI_RL_ROOT/scripts/start_tailrl_piper_bridge.sh"

: "${PIPER_ROS_WORKSPACE:?set PIPER_ROS_WORKSPACE to the Piper ROS catkin workspace}"
: "${CAMERA_ROS_WORKSPACE:?set CAMERA_ROS_WORKSPACE to the camera catkin workspace}"
export ROS_NOETIC_SETUP="${ROS_NOETIC_SETUP:-/opt/ros/noetic/setup.bash}"
export OPENPI_PYTHON="${OPENPI_PYTHON:-$OPENPI_RL_ROOT/.venv/bin/python}"
export SFT_CHECKPOINT="$OPENPI_RL_ROOT/checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500"
export PYTHONPATH="$OPENPI_RL_ROOT/src:$OPENPI_RL_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export ROS_MASTER_URI="http://127.0.0.1:11311"
export ROS_HOSTNAME="127.0.0.1"
```

在激活部署机的 `aloha` conda 环境后设置 bridge 解释器；不要让 bridge 使用 openpi 的新版本 Python：

```bash
export PIPER_BRIDGE_PYTHON="$(command -v python)"
export PIPER_DEPLOY_PYTHON="$PIPER_BRIDGE_PYTHON"
```

在 source ROS 和 Piper overlay 后分别核对两个解释器：

```bash
source "$ROS_NOETIC_SETUP"
source "$PIPER_ROS_WORKSPACE/devel/setup.bash"
"$OPENPI_PYTHON" -c 'import PyQt5, rospkg, cv_bridge, rospy; print("openpi GUI ROS imports OK")'
"$PIPER_BRIDGE_PYTHON" -c 'import piper_sdk, rospy; print("bridge SDK ROS imports OK")'
"$PIPER_DEPLOY_PYTHON" -c 'import piper_sdk, rospy; print("puppet SDK ROS imports OK")'
```

这两条 smoke test 是启动阻断条件，不是可跳过的提示。已检查的 AgileX 环境中，系统 Python 3.8 缺少 `piper_sdk`，而已有 Python >=3.11 openpi 环境也尚未证明能加载与 Python 3.8 ABI 绑定的系统 `cv_bridge`。因此仅复制仓库和 checkpoint 并不足以启动 GUI：必须先提供一个实测可同时 import `PyQt5`、`rospkg`、`cv_bridge`、`rospy` 的 Python >=3.11 GUI 环境（包括为该 Python 构建的 ROS Python bindings），或者后续把 ROS 采集拆成独立 Python 3.8 进程。在第一条 smoke test 通过前，不要启动终端 6，更不要连接真机采集。

先确认 SFT checkpoint 是完整的 50-episode step-2500 输出，server 不会回退到 base model：

```bash
test -f "$SFT_CHECKPOINT/model.safetensors"
test -f "$SFT_CHECKPOINT/assets/trossen/norm_stats.json"
```

## 3. 零写入 dry-run

此节所有命令均不打开机器人、不配置 CAN、不创建 ROS publisher。任何一步失败都先修复，不要加 `--execute` 绕过。

```bash
cd "$OPENPI_RL_ROOT"

python3 scripts/resolve_tailrl_piper_can.py

bash "$PIPER_ROS_WORKSPACE/can_config_tailrl_four_arm.sh"

ROS_NOETIC_SETUP="$ROS_NOETIC_SETUP" \
PIPER_ROS_WORKSPACE="$PIPER_ROS_WORKSPACE" \
PIPER_DEPLOY_PYTHON="$PIPER_DEPLOY_PYTHON" \
  bash scripts/start_tailrl_puppet_stack.sh

PIPER_BRIDGE_PYTHON="$PIPER_BRIDGE_PYTHON" \
  bash scripts/start_tailrl_piper_bridge.sh \
    --active-sides right
```

第一条命令输出的四行 role/serial 必须与上表逐字一致；interface 名称可以变化。外部 CAN helper 无参数时也是 dry-run。puppet launcher 会检查依赖、overlay、serial 映射和冲突进程。bridge 不带 `--execute` 时只解析并打印配置，不 import ROS、不打开 CAN。

## 4. 精确启动顺序

先关闭以前的采集 tmux、Piper/readonly/MIT launch、CAN 调试程序和旧 ROS master。下面每一步使用独立终端，并在该终端重新执行第 2 节所需的环境设置。

完成第 2、3 节的环境和只读检查后，推荐使用同一个入口完成冷启动：

```bash
cd "$OPENPI_RL_ROOT"
bash scripts/start_aloha_eval_gui.sh --tailrl-piper-stack --execute
```

默认是 right-only、building-block basic、policy 端口 8000、bridge 端口 8765。该入口在内部仍隔离启动 ROS master、两个 supervised puppet driver、三路相机、Flow-SDE server、bridge 和 GUI，以满足 Python 3.8/3.11 的依赖边界；用户不需要逐条输入下面六个终端命令。GUI 退出后，supervisor 会按 GUI → bridge → policy server → camera → puppet driver → 自建 roscore 的逆序清理，并把日志写入仓库相对目录 `logs/tailrl_piper_stack/`。如果检测到既有 policy/bridge 端口，会拒绝混用；若只想连接已经运行的服务，继续使用不带 `--tailrl-piper-stack` 的 GUI-only 命令。

不带 `--execute` 的同一命令只做依赖、serial 和 launcher dry-run，不创建控制进程：

```bash
bash scripts/start_aloha_eval_gui.sh --tailrl-piper-stack
```

以下分终端步骤保留用于首次部署诊断和定位某个组件的日志。

### 终端 1：唯一 ROS master

```bash
source "$ROS_NOETIC_SETUP"
roscore
```

### 终端 2：配置四个 adapter，并启动两个 supervised puppet driver

相机 `roslaunch` 必须在此命令之后启动，因为 CAN helper 在配置阶段会拒绝与任何现存 `roslaunch` 并行。

```bash
cd "$OPENPI_RL_ROOT"
ROS_NOETIC_SETUP="$ROS_NOETIC_SETUP" \
PIPER_ROS_WORKSPACE="$PIPER_ROS_WORKSPACE" \
PIPER_DEPLOY_PYTHON="$PIPER_DEPLOY_PYTHON" \
  bash scripts/start_tailrl_puppet_stack.sh --execute
```

该命令是首次写硬件状态的边界：它先取得双 puppet 全栈锁，再调用外部 helper 的 `--apply --up`，再次按 serial 解析接口，然后直接启动仓库内两个 `puppet_driver.py` 子进程。旧 `tailrl_puppet_slaves.launch` 是刻意保持 inert 的兼容提示文件；不要另开一套 slave launch。

### 终端 3：只启动三路相机

```bash
source "$ROS_NOETIC_SETUP"
source "$CAMERA_ROS_WORKSPACE/devel/setup.bash"
roslaunch astra_camera multi_camera.launch
```

另开一个只读检查 shell，五个输入 topic 都必须持续有新消息：

```bash
source "$ROS_NOETIC_SETUP"
for topic in \
  /camera_f/color/image_raw \
  /camera_l/color/image_raw \
  /camera_r/color/image_raw \
  /puppet/joint_left \
  /puppet/joint_right
do
  timeout 3 rostopic echo -n 1 "$topic" >/dev/null || exit 1
done
```

### 终端 4：启动 50-episode SFT 的 TailRL Flow-SDE server

```bash
cd "$OPENPI_RL_ROOT"
"$OPENPI_PYTHON" scripts/serve_tailrl_policy.py \
  --checkpoint-dir "$SFT_CHECKPOINT" \
  --policy-version building-block-sft50-step2500 \
  --default-prompt "Place the building block into the corresponding block" \
  --pytorch-device cuda \
  --port 8000
```

等待模型加载完成。专用 server 必须报告 TailRL/Flow-SDE metadata；普通 ODE server 会在 GUI 连接时被拒绝。

### 终端 5：启动 right-only standalone bridge

先激活含 `piper_sdk` 的 `aloha` 环境，再执行：

```bash
cd "$OPENPI_RL_ROOT"
source "$ROS_NOETIC_SETUP"
source "$PIPER_ROS_WORKSPACE/devel/setup.bash"
export PIPER_BRIDGE_PYTHON="$(command -v python)"

PIPER_BRIDGE_PYTHON="$PIPER_BRIDGE_PYTHON" \
  bash scripts/start_tailrl_piper_bridge.sh \
    --execute \
    --active-sides right \
    --host 127.0.0.1 \
    --port 8765 \
    --accept-timeout-seconds 300 \
    --policy-timeout-seconds 5 \
    --minimum-feedback-hz 60 \
    --speed-percent 100
```

wrapper 会在 `--execute` 边界重新按 serial 解析 master CAN；不要手填 `canN`。bridge 启动时只打开 `master_right`，锁住其当前六关节后进入正常 POLICY 控制。启动初始化不移动夹爪；收到首个经过校验的 POLICY/RESET 目标后，active master 与对应 puppet 的六关节和夹爪使用同一 7 维目标。它等待一个 GUI client，超时或 client 断开即 fail closed。

任何 master MotionCtrl/JointCtrl/EnableArm 之前，bridge 会先只读等待两侧 supervised puppet 的唯一 topic 所有权、fresh 真实 CAN feedback 和 healthy 状态。首次 POLICY 写入还有独立门禁：active master 与同侧 puppet 的六个实际关节必须每关节都不超过 10°，并且实体 teach/gravity-compensation 已退出；否则本次零写入拒绝。现有现场日志曾出现最大约 56.416° 的未对齐状态，这会按设计被拒绝。应在安全断能/人工流程中重新对齐，不能通过放宽 10° 门禁绕过。

正常 `env.step`/reset 的左右 policy message 使用同一个 source session/sequence；只有 active master 的直接 SDK JointCtrl 和左右 puppet driver 的 SDK 写都返回后，bridge 才发布对应 applied ACK。ACK 明确不代表机械臂已经物理到位，实际位置始终以 fresh feedback 为准。

`--policy-timeout-seconds`（环境变量名为 `PIPER_POLICY_TIMEOUT_SECONDS`）默认 5 秒，用来容纳 action chunk 边界上的 VLA inference gap；feedback、bridge heartbeat 和 ROS graph watchdog 在此期间仍然生效。只有测得正常推理确实超过 5 秒时才调整它，不能用放大该值掩盖 policy server 卡死。

### 终端 6：启动 building-block basic GUI

```bash
cd "$OPENPI_RL_ROOT"
PIPER_ROS_SETUP="$PIPER_ROS_WORKSPACE/devel/setup.bash" \
OPENPI_PYTHON="$OPENPI_PYTHON" \
  bash scripts/start_aloha_eval_gui.sh \
    --mode basic \
    --task "Place the building block into the corresponding block" \
    --host 127.0.0.1 \
    --port 8000 \
    --action_horizon 25 \
    --tailrl-collection \
    --tailrl-controller-backend piper_bridge \
    --tailrl-piper-bridge-host 127.0.0.1 \
    --tailrl-piper-bridge-port 8765 \
    --tailrl-piper-active-sides right
```

不要加入 `--tailrl-piper-allow-policy-return`。TailRL collection 会禁用 GUI 内置的普通 local policy launcher。bridge 模式下 env 把左右 policy target 发布到 `/tailrl/policy_target_*`，不会成为 `/master/joint_*` 的第二个 publisher。

## 5. GUI 中建立 8×4 round

连接前完成以下设置：

1. 选择一个有足够空间的输出目录；实际 collection 位于其 `tailrl_rollouts/` 子目录。
2. 保持 `Enable collection` 开启，scoring 使用 `staged_terminal_v1`。
3. `group size` 设为 8，`groups / round` 设为 4；一个完整 round 共 32 个 attempt，整轮只对应同一 policy version。
4. round ID 可显式填写；留空时仅在连接时生成一次，之后锁定。
5. 为第一个 group 填写稳定的 group ID 和 reset-config ID，完成真实物理复位后再勾选 `physically confirmed`，然后连接并开始 attempt。

同一 group 的 8 个 attempt 必须使用相同 reset-config ID 和元数据；四个 group 使用四个不同的物理 reset-config ID。每次 `New attempt` 前都重新完成并确认物理复位。reset/start 失败也会占用已保留 slot；不能把不完整、待评分、跨 policy/scoring 或 aborted 的 round 交给更新程序。

每个 attempt 结束时选择 `SUCCESS`、`FAILURE` 或 `TIMEOUT`，再依据冻结的自主边界 `cam_high` 和 artifact 提交 0/0.2/0.4/0.6/0.8/1.0 分数。人工接管后的成功只能记为 assisted outcome，不能覆盖接管前冻结的 autonomous score。

## 6. POLICY -> HUMAN 操作流程

right-only 模式下按以下顺序操作：

1. 正常 POLICY rollout 时，master right 和 puppet right 均跟随 policy；不要提前按重力补偿键。
2. 在需要接管的 state 点击 `Request HUMAN`，或按默认快捷键 `Ctrl+Shift+T`。GUI 先取消剩余 action chunk、冻结自主边界证据，再向 bridge 发 prepare；在 bridge ACK 前数据源仍不会被伪标为 HUMAN。
3. bridge 保持最后安全动作，并把 right master 置为 standby。此后它永久禁止本进程再次向 master 发送 `JointCtrl`。
4. 现在按机械臂实体重力补偿/示教按钮。固件可能需要数秒才真正变轻；不要按固定等待时间猜测，必须等 GUI/bridge 显示 exact teach feedback 已稳定，即 `ctrl_mode=2` 且 `teach_status=1`。
5. 实际用手确认 master 已变轻，并保持 master 不动；只有此时点击 GUI 的 `确认主臂已变轻`，或按 `Ctrl+Shift+F`。这个明确确认不能省略。
6. bridge 以限速方式让 puppet 对齐 master。开始对齐时六关节最大差必须不超过 30°；对齐期间 master 任一关节移动超过 10°或夹爪移动超过 3 mm 会 fail closed。对齐达到 1°/3 mm 内并稳定后，GUI 才 commit HUMAN。
7. 进入 HUMAN 后再拖动 master。bridge 以 100 Hz 读取 right master 六关节和夹爪反馈，并把绝对目标发送给 right puppet；最大跟随误差超过 60°会 fail closed。此时 master gripper 从 POLICY 驱动切为只读手柄，读取到的夹爪开度会同步给 puppet gripper。
8. GUI 控制/记录循环仍为 30 Hz。HUMAN 时 GUI 不会额外调用一次 `env.step()`，因此不会与 bridge 的 100 Hz 物理命令竞争；它只采样最近的 master command 和 observation 用于训练记录。
9. 完成人工 correction 后标记 `Correction eligible`；若不应进入 correction SFT，则填写非空原因并选择排除。随后结束 attempt 并评分。

当前不要从 HUMAN 切回 POLICY。接管后的 attempt 结束会先要求 bridge hold，使该 bridge epoch fail closed，并在落盘最终硬件水位后关闭旧 bridge 连接。操作者必须再次按实体重力补偿/示教按钮退出 teach，确认 master 已恢复非示教状态；软件不能可靠替代这个实体操作。随后保持 GUI 和当前 round 不退出，只重启 standalone bridge，再点击 `New Attempt`。GUI 会校验并绑定新的 bridge epoch，保留同一份 ledger、JSONL 和全局 command/artifact 序号，然后执行有逐命令 ACK 和审计记录的 RESET。若关闭 GUI，则当前 collection session 会结束，不能用普通 Connect 冒充同一 round 的续采。

## 7. 保存内容、频率与时钟

正式记录频率是 30 Hz，而不是把 100 Hz servo 重复写成 100 份相机数据。bridge 的 100 Hz HUMAN loop 用于控制和高频 master/puppet feedback 监控；GUI 每个记录 tick 保存一组训练证据：

- 三路无损 RGB、14 维 `qpos`、14 维 `qvel`、task prompt，以及真正发送给模型的其余输入；
- policy proposal、最终 emitted action、实际 command source、action chunk/decision/index/generation；
- 夹爪 index 6/13 的执行饱和审计：模型/Flow-SDE trace 保留原始米值，只有实际命令在最后边界确定性限制到 `[0.0, 0.1]` 米；HUMAN 同时保留 master 原始反馈与 puppet 实际命令；
- 每次真实 policy inference 的完整 Flow-SDE chain、随机 transition、time/noise/mask 和 old log-prob；
- 每个 HUMAN step 的独立 model-ready observation、master command 和 correction 审核；
- 第一次 HUMAN 生效或自主终止前的独立 immutable boundary artifact；
- round/group/reset/episode/member、request/ACK、terminal score 和 assisted outcome。

JSONL 文件名形如：

```text
<GUI_OUTPUT>/tailrl_rollouts/tailrl_collection_<round>_<timestamp>_<id>.jsonl
```

lossless observation 位于：

```text
<GUI_OUTPUT>/tailrl_rollouts/observations/<round>/
```

每个 observation 使用未压缩、`allow_pickle=False` 的 NPZ 和独立 JSON manifest；两者路径、kind/index/identity 和 SHA-256 都写入 JSONL 并在训练前交叉验证。H.264 和普通 debug JSONL 仅用于查看，不能恢复训练像素。

不需要 RTC/NTP 来对齐同一进程内的数据。每个 ROS callback 在**收到**三路 image 和两路 puppet JointState 时记录 `time.monotonic()`，并额外保留消息存在时的 ROS header stamp。一次 observation 是锁内复制的“各 source 最新样本集合”，明确不是硬件同步帧：

- manifest 的 `audit_metadata.capture_timing` 保存 snapshot monotonic time、每个 source 的 receipt time/header/age，以及最大 receipt skew；
- TailRL 默认拒绝任一 source age 大于 0.25 秒，或五个 source 的 receipt skew 大于 0.10 秒；
- ROS header stamp 只作审计，freshness 和 skew 一律用同一进程的 monotonic receipt clock；
- `capture_timing` 不会进入 policy/model payload，因此不会改变模型输入或训练解码结果。

这些同步写盘仍需在目标 RAID 上测量 30 Hz 的尾延迟；尚不能把 CPU 单测等同于真机存储吞吐验证。

## 8. 数据验证和一次 round 更新

GUI 状态栏给出的完整 JSONL 路径赋给 `COLLECTION_JSONL`，然后在 openpi 环境、仓库根目录运行：

```bash
export COLLECTION_JSONL="${COLLECTION_JSONL:?set COLLECTION_JSONL from the GUI status}"

"$OPENPI_PYTHON" scripts/train_tailrl.py validate-data \
  --config examples/aloha_real/tailrl_building_block.json \
  --repo-root "$OPENPI_RL_ROOT" \
  --collection-jsonl "$COLLECTION_JSONL"

"$OPENPI_PYTHON" scripts/train_tailrl.py advantage-only \
  --config examples/aloha_real/tailrl_building_block.json \
  --repo-root "$OPENPI_RL_ROOT" \
  --collection-jsonl "$COLLECTION_JSONL"
```

`validate-data` 必须先通过；它验证完整 4×8、policy/scoring/action/reset 契约、Flow-SDE replay、observation manifest/hash/identity 和 lossless payload。`advantage-only` 只打印每组 TailRL 权重，不能替代完整验证。

默认配置启用 correction 和 50 条 demo source，因此本 round 至少要有一个人工审核为有效的 HUMAN correction，否则正式更新会按设计失败。验证通过后只做一次同步 optimizer step：

```bash
"$OPENPI_PYTHON" scripts/train_tailrl.py collection-update \
  --config examples/aloha_real/tailrl_building_block.json \
  --repo-root "$OPENPI_RL_ROOT" \
  --collection-jsonl "$COLLECTION_JSONL" \
  --initial-policy-version building-block-sft50-step2500 \
  --next-policy-version building-block-tailrl-round-0001 \
  --device cuda
```

更新只读取落盘数据，不会打开 ROS 或驱动机器人。输出默认位于 `checkpoints/pi05_aloha_building_block_tailrl/building-block-tailrl-round-0001/`。下一轮必须用该目录重启 dedicated server；TailRL checkpoint 的 lineage 从 `metadata.json` 自动继承，不要再传与其冲突的 sampler、normalization 或 horizon override。

## 9. 故障、退出和恢复

以下任一情况都会 fail closed：master/puppet feedback 丢失、joint/gripper 不严格高于 60 Hz 或超过 0.1 秒未更新、真实 status/low-speed 诊断停止推进或超过 1 秒未更新、policy pair skew/target 过期、ROS topic 所有权变化、teach 状态异常、对齐/跟随越界、socket/heartbeat 断开、非法 action/gripper 或 observation timing 不合格。fail closed 后软件停止继续发布新物理目标，并把已经越过控制初始化边界的 active master 置为 standby；从未写过控制帧的 master 只断开连接，不发送多余 MotionCtrl。该 bridge 进程不支持原地恢复。

遇到异常运动时先使用现场硬件急停/断能，不要依赖 GUI。软件侧按以下顺序退出：

1. 停止或关闭 GUI，让 client 发 hold/close。
2. `Ctrl+C` 结束 bridge，确认它打印 fail-closed/close。
3. `Ctrl+C` 结束 puppet launch。
4. 结束相机 launch，最后结束 `roscore`。

puppet launcher 会先发 SIGTERM 并等待 driver 的有界清理；若最新四类反馈仍 fresh/healthy，driver 在断开 CAN 前只写一次当前实测六关节和夹爪开度的 HOLD。反馈 stale/fault 时退出路径不从缓存制造 HOLD，也不会调用 `DisableArm`；超时后 launcher 才使用 SIGKILL。

重启前确认机械臂状态和工作区安全，清掉旧进程。此处必须区分两种恢复方式：

- **同一 4×8 round 内仅轮换 bridge epoch，两个 supervised puppet driver 和 GUI 仍健康运行：**不要重新运行 CAN helper，也不要把接口 down，更不要关闭终端 6。先结束并评分当前 attempt，等待 GUI 显示旧 epoch 已封存；退出实体 teach、按第 3 节重跑只读 resolver/bridge dry-run，再只重启终端 5。bridge 就绪后在原 GUI 点击 `New Attempt`；GUI 会重绑新 epoch，并在开始 rollout 前完成事务 RESET。
- **放弃当前 collection、重新启动 bridge/GUI：**可以关闭终端 5、6后重新连接，但这会建立新的 collection session，而不是继续旧 round。旧 JSONL/NPZ/manifest 必须保留作审计，不能把两个 session 手工拼成一个 4×8 round。
- **完整 puppet + bridge stack 都已退出：**`DisconnectPort()` 不会自动把 Linux CAN interface 变回 DOWN，而外部 `can_config_tailrl_four_arm.sh --apply --up` 会有意拒绝任何仍为 UP 的接口。先确认没有 bridge、puppet、Piper、ROS launch、`candump` 或 `cansend` 进程占用四臂 CAN；再按 immutable serial 解析当次接口并逐个 down，绝不能沿用旧的 `canN`：

```bash
cd "$OPENPI_RL_ROOT"
while IFS=$'\t' read -r role iface serial; do
  printf 'bringing down %-13s serial=%s interface=%s\n' "$role" "$serial" "$iface"
  sudo ip link set dev "$iface" down
done < <("$PIPER_DEPLOY_PYTHON" scripts/resolve_tailrl_piper_can.py --format tsv)
```

down 完成后重新执行第 3 节所有 dry-run，再按第 4 节从终端 2 开始完整启动。任何进程仍可能持有 CAN 时都禁止执行上述 down 命令；auxiliary adapter 不在 resolver 输出中，也不得修改。

不要在 HUMAN session 中点 reset 后继续，也不要绕过 serial、topic graph、freshness 或 operator-confirmation 检查。已经写出的 JSONL/NPZ/manifest 保留作故障审计；不完整 round 不参与训练。

## 10. 当前安全限制

- 仅右侧 POLICY -> HUMAN 原型经过人工动作验证；left takeover 未验证，所以首次部署固定 `--active-sides right` / `--tailrl-piper-active-sides right`。
- openpi-RL 新 bridge + GUI + Flow-SDE + lossless storage 组合尚未完成端到端真机验证。
- HUMAN -> POLICY 未验证且默认禁用；不要传 `--tailrl-piper-allow-policy-return`。
- POLICY/RESET 会向 active master 和对应 puppet 同步发送夹爪目标；HUMAN 模式不再命令 master gripper，只读取其反馈并同步到 puppet gripper。
- 50 条旧数据中存在略高于 0.1 米的夹爪读数；物理命令严格限制为 0.1 米，但原始 policy/master 值不会覆盖或伪装成已执行值。TailRL log-prob 始终对应未改写的 policy 样本。
- 只能使用仓库 supervised MoveJ `0x00` puppet driver，不能使用外部 ordinary slave、MIT `0xAD`、readonly stack 或重复 publisher。
- 100 Hz 控制不代表 100 Hz 训练存储；训练 observation 按 30 Hz 采样，且是带 monotonic 审计的 latest-sample bundle，不宣称硬件同步。
- 首次正式 4×8 采集前，必须先完成 right-only 小动作、夹爪、接管延迟、故障退出、30 Hz RAID 写盘和完整 artifact reload 的现场验收。
