# ALOHA 单臂插块 TailRL 闭环

本文说明 `openpi-RL` 中第一版 TailRL + 人工纠错 SFT 的边界、数据契约和运行顺序。所有 TailRL 路径都显式启用；原有 SFT、ODE 推理和普通评估默认行为不变。

## 当前实验输入

- 训练配置：`pi05_aloha_building_block_baseline`
- 50 条示范：`Datasets/building_block-2_lerobot`
- 期望父 SFT checkpoint：
  `checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500`
- TailRL 配置：`examples/aloha_real/tailrl_building_block.json`
- binary 对照配置：`examples/aloha_real/tailrl_building_block_binary.json`
- TailRL 输出：`checkpoints/pi05_aloha_building_block_tailrl/`
- 默认一轮：4 个 group × 每组 8 条尝试；两个数字均可配置，`group_size` 必须至少为 2。

父 SFT 由 `scripts/train_building_block_baseline_after_5h.sh` 延迟启动。这里记录的是脚本将生成的精确路径，不代表 checkpoint 已经生成。TailRL server 和 trainer 都要求上述目录中存在 `model.safetensors` 和 normalization assets；文件不存在时立即报错，不会退回 `pi05_base_pytorch`。TailRL 输出目录与父 SFT 目录必须分离，因此不会覆盖原始 SFT checkpoint。

## 算法边界与来源

### TailRL 原论文

数学目标与组内权重来自 [*Tail-Likelihood Reinforcement Learning* arXiv v1](https://arxiv.org/html/2609.02987v1)（`2609.02987v1`，2026-09-02），重点对应第 3、4 节、附录 C 和 J.5。无版本链接目前指向 2026-09-09 的 v2；相关算法段落已交叉核对，没有据此改变实现。实现固定使用同一输入、同一采样策略版本的一组独立 rollout，按 reward 升序计算 gap-over-survivors 权重，再组内中心化。

本仓库对每组轨迹取平均，所以使用

```text
A_i = N * (omega_i - mean_group(omega))
```

以保持论文 group-sum 估计器的尺度。不做组内标准差归一化，也不做全 batch whitening。中心化的有限样本估计器对应 `J^(N-1)` 的梯度；默认 `N=8`，即有限阶目标 `J^7`。真机复位只能近似相同初态，因此这里不宣称严格满足论文同一输入 i.i.d. 定理的全部前提。

核对过 [TailRL 官方代码 commit `bd2e73a`](https://github.com/Zanette-Labs/TailRL/tree/bd2e73a4042d8f27bf0479781238aa93e8f45093)：

- `experiments/text_maze/verl/trainer/ppo/core_algos.py::compute_tailrl_outcome_advantage`
- `experiments/imagenet_localization/core/advantages.py::tailrl_advantage`

两处都采用 gap-over-survivors、乘 `N`、组内均值中心化。GUI 实验中固定 `N=8` 的特殊缩放不作为本仓库规范。

### RLinf Flow-SDE

Flow-SDE 参考 [RLinf commit `401ae562`](https://github.com/RLinf/RLinf/tree/401ae56294ca2d388e1646794d64b1631d2a8367)：

- `rlinf/models/embodiment/openpi/openpi_action_model.py::_sample_actions_with_prefix_cache`
- `sample_mean_var_val`
- `get_log_prob_value`
- `get_logprob_norm`

本实现每条 denoising chain 均匀选一个可用 step 使用 Gaussian SDE transition，其余 step 走 Euler ODE。保存并重算的是扩展 denoising 轨迹上这个已发生 Gaussian transition 的条件 log-prob，不是最终动作的边缘 log-prob。初始标准高斯和均匀选 step 的概率与参数无关，因此不进入 actor gradient；这也不是从“每步都随机”的链上再抽样，所以不乘 `num_steps`。

rollout 必须保存完整 chain、随机 step、transition 前后 latent、time grid、噪声配置、old log-prob、预处理/归一化/sampler 版本以及有效 action mask。只有最终动作的旧数据不可训练，也不能另采一条链冒充原 rollout。

默认概率 mask 是实际执行的 action chunk 前缀和真实机器人 14 维；网络仍输出 `50 × 32`，broker 最多执行前 25 步。该 mask 是沿用 RLinf action-chunk/action-env-dim 裁剪思路的工程近似，必须与实际执行审计记录一致。

### 本项目新增部分

下列内容不是 TailRL 论文定义：

- POLICY/HUMAN/TRANSITION/RESET/STOPPED 请求—确认状态机；
- 第一次 HUMAN 生效即封存自主边界；
- `staged_terminal_v1` 六档终止评分及独立 assisted outcome；
- 经人工审核的 HUMAN correction flow-matching loss；
- 旧 50 条 demo 的独立 replay loss；
- 真机 JSONL、lossless observation sidecar、group ledger 和 deployable checkpoint 协议。

控制权事件只参考了 [gym-hil `intervention_utils.py`（commit `b037a86d`）](https://github.com/huggingface/gym-hil/blob/b037a86dff24740f795aa04fc8ee94146a43756d/gym_hil/wrappers/intervention_utils.py) 和 RLinf 的人机协作入口；Piper 命令驱动没有从其他机器人直接移植。

联合目标为

```text
L_total = 1.0 * L_tail + 1.0 * L_correction + 0.2 * L_demo
```

这些只是可诊断的起始权重，不是论文最优值。训练器从正式联合更新的同一次随机 forward/backward 中记录逐源 raw/weighted gradient norm、重构联合梯度误差和 clip 前范数；另提供不更新参数的一次性静态权重建议，不会在线自动重平衡。

## 采集与接管语义

TailRL collection 只接受专用 Flow-SDE server。连接时锁定：

- `tailrl_enabled=true`
- `policy_version`
- `preprocessing_version`
- `action_normalization_id`
- `sampler_version`
- `tailrl_backend=flow_sde`
- `tailrl_network_action_horizon=50`
- `tailrl_network_action_dim=32`
- `tailrl_max_executed_action_horizon`（1 到 25）
- `tailrl_robot_action_dim=14`

任何响应缺 trace、字段变化或普通 ODE server 都会在发命令前失败。每次真实 policy inference 保存一次完整 Flow-SDE trace 和无损 wire observation；POLICY 控制步只引用 decision/chunk。每个 HUMAN 控制步单独保存可恢复 observation，供 correction chunk 从任意 offset 开始。

侧车采用不压缩 NPZ（`allow_pickle=False`）和独立 JSON manifest；引用、manifest、文件名、SHA-256、artifact kind/index 及 round/group/episode 身份均会交叉验证。H.264 和普通 VLA debug JSONL 只用于查看，不能作为训练像素来源。

控制按钮只发送请求。只有硬件 controller adapter 确认后，状态和命令来源才改变。进入 HUMAN 与交还 POLICY 都会取消剩余 chunk；交还后必须取得切换边界之后的新观测再推理。第一次 HUMAN 确认会封存自主边界；之后即使交还 POLICY，`ever_intervened` 也保持为真，直到复位并开始新 attempt。

物理 episode 可在接管后继续：

- `R_autonomous` 只标注第一次接管前的冻结边界；
- 后续成功仅写 `assisted_success=true`，不会覆盖自主分数；
- 只有实际 HUMAN 且明确审核为 `correction_valid=true` 的连续片段进入 correction SFT；
- POLICY 失败动作、TRANSITION、RESET、同步异常和被排除的人工作业都不会进入正向模仿。

当前仓库的 Piper 环境没有 leader/master command 输入 API，因此默认 `UnavailableControllerAdapter` 会禁用接管按钮。`MockControllerAdapter` 只用于 CPU 测试。要在真机启用接管，必须实现 `ControllerAdapter` 并完成目标机器的控制周期、限位、急停和切换延迟验证；不能把当前 mock 结果视为真机接管完成。

## Reward

默认 `staged_terminal_v1` 只在冻结的自主结束边界打一次分：

| R | 当前边界状态 |
|---:|---|
| 0.0 | 未稳定抓起正确积木，或已掉落且未有效插入 |
| 0.2 | 稳定抓持并离桌，未送到正确槽口 |
| 0.4 | 已到正确槽口接近区，未有效进入 |
| 0.6 | 已部分进入槽口 |
| 0.8 | 已完全就位，尚未释放或未完成稳定性确认 |
| 1.0 | 正确就位、释放，并保持至少 1 秒 |

分数看当前状态而非历史最高阶段。成功、任务失败、超时或第一次 HUMAN 生效会封存自主边界；设备/数据截断保持不可训练，不自动当作 0 分。schema/reward 还提供 `binary_v1` 对照：完整自主成功为 1，否则为 0；它是 MaxRL 特例，不能代替六档 reward 的效果验证。

## 推荐运行顺序

以下命令从仓库根目录执行。先进入本项目可用的 Python 环境，并确保 `PYTHONPATH` 指向当前 checkout，而不是另一个 editable checkout：

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src"
```

### 1. 确认父 SFT 已完成

```bash
CKPT=checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500
test -f "$CKPT/model.safetensors"
test -f "$CKPT/assets/trossen/norm_stats.json"
```

### 2. 启动随机策略 server

第一轮 policy version 必须在 server、collection 和 trainer 三处完全一致：

```bash
python scripts/serve_tailrl_policy.py \
  --checkpoint-dir checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500 \
  --policy-version building-block-sft50-step2500 \
  --pytorch-device cuda \
  --port 8000
```

默认 sampler 为 10 steps、noise level 0.4、忽略最后一步、shared-uniform step。更改这些分布参数时必须更改 sampler version/policy version 并重新采集，不能复用旧 round。

### 3. 采集完整 round

先保持上述 TailRL server 独立运行，再另开终端，以数据集中的精确 task prompt 启动 GUI：

```bash
bash scripts/start_aloha_eval_gui.sh \
  --mode basic \
  --task "Place the building block into the corresponding block" \
  --host 127.0.0.1 \
  --port 8000 \
  --action_horizon 25
```

勾选 **TailRL collection (opt-in)** 后，GUI 会关闭普通 ODE local-server launcher；点击 `Connect` 连接已经独立启动的 Flow-SDE server。scoring version、round、group size 和 groups/round 必须在连接前选定，连接后锁定。GUI 的 `--action_horizon`、server 的 executed horizon 和实验 JSON 的 `execution_chunk_horizon` 必须完全相同；默认均为 25。

确认 round、group、命名 reset config 和物理复位；默认收满 4 组、每组 8 个 slot。同一组的 8 条必须复用同一 reset ID/metadata，4 个 group 必须使用 4 个不同的 reset ID。任务失败以及 reset/start 失败仍占 slot；缺失成员、待评分、截断、版本混合或 aborted round 会阻止更新，需新建 round 重采。

操作顺序：

1. `New attempt`：可启动 runner，但每次 attempt 都必须先重新确认该 reset config 已物理复位。
2. `Request HUMAN` / `Request POLICY`：仅发请求，等待 controller ACK。
3. `Correction eligible` 或填写原因后 `Exclude correction`。
4. 用 `SUCCESS` / `FAILURE` / `TIMEOUT` 结束物理 attempt。
5. 只依据 GUI 的 frozen `cam_high` preview，或 `Open frozen artifact folder` 中的 NPZ/manifest，选择分数并 `Submit / replace score`。preview 不可用时不会用 live frame 顶替，应先检查冻结 artifact；不得依据接管后实时画面给自主段评分。`End SUCCESS` 只允许 1.0，`FAILURE/TIMEOUT` 不允许 1.0，`FIRST_HUMAN` 则按冻结状态选择任意合法档位。

GUI 状态中给出的 `log_path` 是后续命令的 `--collection-jsonl`。

### 4. 无模型的数据检查与 advantage 检查

```bash
python scripts/train_tailrl.py validate-data \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl

python scripts/train_tailrl.py advantage-only \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl
```

`validate-data` 会验证完整 4×8、同 policy/scoring/reset/action-layout 契约、每个 policy decision 的执行前缀和 Flow-SDE replay，并实际加载所有 observation sidecar，核对 manifest、hash 与身份。`advantage-only` 会验证 round/schema/group/score/Flow-SDE 记录并打印每组 omega/advantage，但不会解引用并哈希检查全部 observation sidecar，不能替代前一个命令。

### 5. 梯度诊断/一次性校准

```bash
python scripts/train_tailrl.py diagnose-gradients \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl \
  --initial-policy-version building-block-sft50-step2500 \
  --device cuda

python scripts/train_tailrl.py calibrate-weights \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl \
  --initial-policy-version building-block-sft50-step2500 \
  --device cuda
```

校准只输出建议，不写模型，也不自动改配置。零/极小梯度会给出诊断，不会通过除以极小数产生巨大系数。

### 6. 一轮同步更新

```bash
python scripts/train_tailrl.py collection-update \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl \
  --initial-policy-version building-block-sft50-step2500 \
  --next-policy-version building-block-tailrl-round-0001 \
  --device cuda
```

完整 round 只调用一次 `optimizer.step()`；轨迹可 microbatch 累积，但参数在全轮完成前不会改变。不训练 critic，不使用 PPO ratio clipping、reference KL 或额外 GRPO loss。actor score 对每条轨迹的有效 policy decisions 求和，不按轨迹长度平均。

第一轮默认输出为 `checkpoints/pi05_aloha_building_block_tailrl/building-block-tailrl-round-0001`。后续 round 必须先用上一轮可部署 checkpoint 启动 server：

```bash
python scripts/serve_tailrl_policy.py \
  --checkpoint-dir checkpoints/pi05_aloha_building_block_tailrl/building-block-tailrl-round-0001 \
  --pytorch-device cuda \
  --port 8000
```

对 TailRL checkpoint 不要再传 policy/sampler/preprocessing/normalization/horizon override；server 会从 `metadata.json` 自动继承这些 lineage 字段，冲突的显式 override 会被拒绝。重启 server 后重新连接 GUI，建立新的 round。采完 round 2 后严格 resume：

```bash
python scripts/train_tailrl.py collection-update \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/round_0002.jsonl \
  --resume-checkpoint checkpoints/pi05_aloha_building_block_tailrl/building-block-tailrl-round-0001 \
  --next-policy-version building-block-tailrl-round-0002 \
  --device cuda
```

resume 会恢复模型、optimizer、累计 round/step，并严格核对父 SFT lineage、sampler、action layout、scoring、loss 权重、参数集合及采集 policy version。连续 resume lineage 内不能改变这些契约；若要改变，必须从父 SFT 开新 lineage，使用新的 policy/sampler version、独立 output dir 并重新采集。

`offline-one-step` 与 `collection-update` 都只消费已落盘 round，不会采集或驱动真机；前者用于明确表达离线 smoke test。但它不是 dry-run：仍会执行一次真实 optimizer step 并导出 checkpoint，也要求新的 policy version：

```bash
python scripts/train_tailrl.py offline-one-step \
  --config examples/aloha_real/tailrl_building_block.json \
  --collection-jsonl /path/to/tailrl_collection.jsonl \
  --initial-policy-version building-block-sft50-step2500 \
  --next-policy-version building-block-tailrl-smoke \
  --device cuda
```

### 7. 独立评估汇总

```bash
python scripts/train_tailrl.py eval \
  --collection-jsonl /path/to/evaluation_collection.jsonl
```

汇总字段包括 `autonomous_success_rate`、`assisted_success_rate`、`mean_autonomous_score`、`metrics_by_scoring_version`，以及 completed/aborted/incomplete/malformed/pending 等计数。仅当输入全为 `staged_terminal_v1` 时额外输出兼容字段 `mean_staged_score`；混合 scoring version 时三个顶层指标为 `null`，必须看分版本指标。

成功率分母是有合法 terminal annotation 的 episode；aborted、incomplete 和 invalid 只单独计数。`assisted_success_rate` 是所有已标注 episode 中 `assisted_success=true` 的比例，不是“已接管样本中的条件成功率”。它和平均阶段分都不能替代未辅助完整成功率。

### 8. binary 对照

binary 实验使用独立的 `examples/aloha_real/tailrl_building_block_binary.json`，并在 GUI 连接前选择 `binary_v1`。它必须使用独立 policy version、rollout/output lineage；整个 round 不能混用 scoring version，后续 resume 也必须保持 binary 配置完全一致。不能只在 GUI 改成 binary 而仍把 staged JSON 交给 trainer。

## 参数冻结与 checkpoint

第一版冻结视觉/语言 backbone，只训练实际参与 action forward 的 expert/model 和 action/time adapter；未参与 forward 的 expert LM head 显式冻结。启动时会输出并保存精确 trainable/frozen 参数名称和计数，resume 时重新核对。两个 FM loss 都只在有效时间步和真实 14 维上平均，padding 的 18 维不会产生梯度。

每轮输出目录包含：

- `model.safetensors`
- `optimizer.pt`
- 从父 SFT 复制的 `assets/`
- 包含 lineage、policy/sampler/scoring/config/loss 权重、参数审计、round log 的 `metadata.json`

写入使用新目录的原子发布；拒绝覆盖已有 checkpoint 或写进父 SFT 树。

## 失败即停止的条件

以下情况不会被静默跳过：父 SFT/normalization assets 缺失；demo 不是预期 50 条；correction 已启用但无审核合格片段；组不完整或待评分；跨版本/跨评分规则；只保存最终动作；observation hash/身份错误；执行前缀不连续；old log-prob 与重放不一致；采集期间或整轮 backward 前参数变化；resume lineage/config 不一致。

## 验证边界

CPU 单元测试覆盖 TailRL 数值与有限阶期望梯度、group 隔离、Flow-SDE 重算与梯度、mask/reduction、接管状态机、lossless artifact、collection assembler、correction chunk、同步单步、梯度诊断、checkpoint/resume，以及默认 ODE/SFT 路径的回归。

尚未验证以下层级：以真实 2B SFT checkpoint 启动 dedicated server；GPU 上完整 4×8 update/export/resume；PyQt GUI 的人工交互；ROS/Piper 真机闭环。当前 `UnavailableControllerAdapter` 下 HUMAN 按钮会禁用，必须实现并验证目标机器的 controller adapter 后才能真接管。默认 `correction_enabled=true`，因此没有至少一个审核合格 HUMAN segment 时更新会按设计失败。

POLICY/HUMAN/boundary 的无压缩 NPZ 目前同步写盘；目标 RAID 上的控制周期、尾延迟与吞吐尚未实测，不能据此声称保持 30 Hz。默认验证不会发送机器人命令。

## 回退

本功能按小提交交付。需要撤销时优先按依赖逆序执行 `git revert <commit>`；不要用 `reset --hard`，也不要删除或覆盖父 SFT、原始 50 条 demo、collection JSONL/sidecar。
