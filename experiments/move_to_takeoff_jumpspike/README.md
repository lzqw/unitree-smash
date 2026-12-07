# Move-to-Takeoff + Frozen Jump-Spike (`move_to_takeoff_jumpspike`)

在**完全保留既有跳起扣球策略及其全部文件/权重不动**、并对 **Approach Actor、Recovery Actor、Base Actor、Normalizer、`log_std` 进行 SHA256 逐比特冻结**的前提下，为搭载 6 kg PiPER 机械臂与羽毛球拍的 Unitree Go2 增加一套独立的**基础移动策略（`BasicLocomotionPolicy`）**，实现：

> **小范围任意方向/航向起始位姿或球落点平移** → **最优起跳点规划** → **全向基础移动 + 闭环助跑桥接** → **物理连续无瞬移交接** → **100% 冻结跳起扣球 + 落地恢复（Complete5）**

所有新增代码、训练脚本、模型权重与评测结果均严格隔离在 `/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/` 目录内，零改动 `/home/autodrive/LZQW/unitree_smash`、`/home/autodrive/supermimic_e1_v2_recovery_scale` 或既有权重文件。

---

## 1. 冠军跳起扣球策略选择与冻结审计

### 1.1 候选对比与选择依据

在所有磁盘已验证的完整端到端（Complete5：空中正手击球 + 过网 + 对方合法目标区落点 + 无机器人触网 + 落地直立恢复）候选策略中，选取综合验证成功率最高的 **`V33d BacklineGuard`** 作为冻结冠军策略：

| 候选策略 | `FIXED128` Relaxed C5 | `FIXED128` Strict C5 | `INDEPENDENT512` Relaxed C5 | `INDEPENDENT512` Strict C5 | 640 局综合 C5 | 选中 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v33d_backlineguard_final_optimal`** | `98/128 (76.56%)` | **`86/128 (67.19%)`** | **`406/512 (79.30%)`** | **`356/512 (69.53%)`** | **`504/640 (78.75%)`** / **`442/640 (69.06%)`** | **Yes** |
| `ppo_run03_iter02` | `100/128 (78.12%)` | `77/128 (60.16%)` | 未验证 | 未验证 | — | No |
| `v35d_longpulltight` | `98/128 (76.56%)` | `83/128 (64.84%)` | 未验证 | 未验证 | — | No |
| `ppo_run02_best` | `98/128 (76.56%)` | `83/128 (64.84%)` | `400/512 (78.12%)` | `315/512 (61.52%)` | `498/640 (77.81%)` / `398/640 (62.19%)` | No |

- **冠军权重路径**：`/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt`
- **磁盘文件 SHA256**：`a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b`

### 1.2 密码学冻结保护（`FrozenJumpSpikeGuard`）

[`champion_registry.py`](./champion_registry.py) 中的 `FrozenJumpSpikeGuard` 在加载冠军模型后强制执行：
1. 对全部 **25 个** 跳起扣球 Actor 张量（`approach`: 6、`recovery`: 6、`base + normalizer + log_std`: 13）设置 `requires_grad_(False)` 与 `.eval()`；
2. 记录运行前的原始字节 SHA256 摘要与 CPU 克隆快照；
3. 在全部仿真评估结束后逐张量执行 `torch.equal` + SHA256 校验并输出 `frozen_weight_audit.json`：
   - `full_actor_sha256`: `57d1710a27c9afbd595fdf7d9f038daf69d8ff6cdfbcdd6912b18c25cc255bcc`
   - `approach_sha256`: `137c7bbe1e16959a8b9ec0491f76f22df827587e07815000f27145c156c5b4db`
   - `recovery_sha256`: `743b1731ec844ef4bdd2a975732d1d65916945f9aab3c536187d56bd4c2fb724`
   - 所有官方 16 kHz 评估均满足 `all_requires_grad_false = true`、`all_bitwise_unchanged = true`、`changed_keys = []`。

---

## 2. 系统架构设计

本方案采用**两阶段（Phase 0 移动 → Phase 1 冻结跳起扣球）+ 双子阶段基础移动（Subphase 0A + Subphase 0B）**模块化架构，与冻结跳起扣球权重 **100% 参数隔离**：

```text
任意小范围初始位姿 (x0, y0, yaw0) / 球落点平移 (Δx, Δy)
  │
  ▼  [OptimalTakeoffPlanner] (takeoff_planner.py)
  │  因果 RK4 空气阻力弹道预测 + 球网安全约束 (x_takeoff <= 0.68 m << x_net = 1.50 m)
  │  → 计算最优起跳锚点 (anchor_x, anchor_y, 0) 与最佳起跳点 (0.625 + Δx, 0.013 + Δy)
  │
  ▼  [Phase 0 — Subphase 0A: 全向载重基础移动] (LoadedGo2LocomotionActor, 50D -> 12D)
  │  模型: runs/loco_ppo_v2_polish/basic_locomotion_best.pt
  │  SE(2) 闭环速度指令 (vx, vy, wz) + 航向优先减速 + 5.0 rad/s 机械臂限速保持
  │  → 从前后/左右/斜向/±30° 偏航稳定移动至锚点 (误差 ~2 cm, 0 摔倒)
  │
  ▼  [Phase 0 — Subphase 0B: 闭环助跑起跳桥接] (RunInBridgeActor, 55D -> 12D)
  │  模型: runs/run_in_bridge_v2_polish/run_in_bridge_best.pt  (1 kHz 精调推荐)
  │        runs/run_in_bridge_v1/run_in_bridge_best.pt         (500 Hz 对比版)
  │  2.00 s 闭环跟踪 16 kHz 标称起跳准备轨迹 (runs/g0_nom_ref_16khz_0_200.npz)
  │  同时执行因果影子观测器预热 (Go2WalkTransfer.last_raw 仅前向观测，零权重修改)
  │  → 精准送达最佳起跳入口 (x=0.625+Δx, y=0.013+Δy, z≈0.191 m, yaw≈-6.4°, vx≈+0.29 m/s)
  │
  ▼  [无缝物理交接 @ t_handoff_init = 2.00 s] (move_and_jumpspike_env.py)
  │  50 Hz 奇偶拍对齐 + 局部跳起时钟对齐 + 连续 11 帧 policy_history + 不偏移真实球坐标 (--no-goal-anchor)
  │
  ▼  [Phase 1 — 100% 冻结冠军跳起扣球 + 落地恢复] (V33d BacklineGuard)
     起跳 → 空中拍面击球 → 羽毛球过网落入对方有效区 → 落地直立恢复 (Complete5)
```

### 关键工程发现（为什么这套设计有效）

1. **原厂空载 `go2_flat_baryn` 无法直接用于全向小范围移动**：挂载 6 kg PiPER 机械臂后，原厂空载步态在 32 方向测试中仅 `1–4/32` 到达且 `12–23/32` 摔倒；单独训练载重全向 PPO 策略（`loco_ppo_v2_polish`）后达到 **`32/32 (100%)` 到达、`0` 摔倒**。
2. **在 `t = 0.00 s` 静态交接必然崩盘**：G07 内部 `Go2WalkTransfer` 在 `t = 0.00 → 2.08 s` 对关节初值高度敏感（`±0.05 rad` 差异即可失稳，实测 `th=0.00 s` 端到端 `REL_c5` 仅 `3.12%`）。引入时间索引闭环 `RunInBridgeActor`（Subphase 0B）并在 `t = 2.00 s` 精确交接，将 `REL_c5` 提升 **14 倍以上**。
3. **因果影子观测器预热（Shadow-Observer Warm-up）**：在 Subphase 0B 期间同步用真实公开观测前向更新 `Go2WalkTransfer.last_raw`（严格零权重修改），将交接后 `t = 2.00 → 2.08 s` 8 个控制拍的 `last_raw` RMSE 降低 **5 倍**（`0.86 → 0.17`）。
4. **保持真实球坐标（`--no-goal-anchor`）+ 1 kHz 物理精调（`run_in_bridge_v2_polish`）**：不在交接时篡改 `env.goal_position_w`，避免破坏 `FullRacketRallyControllerV4` 的羽毛球落点预测；同时将 Subphase 0B 在 `dt = 0.001 s` 下精调，大幅减少拍框误击（`frm: 36 → 17`），使 16 kHz 下空中正手击球率跃升至 **`103–104/128 (80.5%–81.3%)`**，且机器人触网故障降为 **`0/256`**。

---

## 3. 实验与验证结果

### 3.1 纯基础移动能力（Subphase 0A：32 方向全向 SE(2) 压力测试）

测试覆盖前进（25–70 cm）、后退（20–50 cm）、左右横移（25–60 cm）、四象限斜向与 `±30°` 纯原地/复合偏航（[`runs/loco_ppo_v2_polish_eval/locomotion_sweep.json`](./runs/loco_ppo_v2_polish_eval/locomotion_sweep.json)）：

| 配置 | 到达率 | 摔倒 | 平均耗时 | 平均位置误差 | 平均航向误差 | 平均机身高度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ppo_tight_25mm` | **`32/32 (100%)`** | **`0`** | `1.97 s` | **`2.10 cm`** | **`0.75°`** | `0.311 m` |
| `ppo_brisk_neutral` | `32/32 (100%)` | `0` | `1.84 s` | `2.69 cm` | `0.92°` | `0.309 m` |
| `ppo_neutral_smooth` | `32/32 (100%)` | `0` | `2.14 s` | `3.04 cm` | `1.00°` | `0.311 m` |

### 3.2 锁定 16 kHz (`dt = 6.25e-5 s`) 官方 `FIXED128` 端到端基准结果

所有下表结果均在**官方锁定 16 kHz GPU PhysX**、官方 `score_terminal_episode` 协议与通过 SHA256 冻结审计下测得（`numerical_failures = 0`）：

#### A. 场景一：`small_range_robot_f128`（128 局官方发球 + 机器人小范围随机位移 `x ∈ [-55, +35] cm, y ∈ [-55, +55] cm, yaw ∈ [-30°, +30°]`，平均移动 `0.80 m`，最远 `1.27 m`）

| 方案（16 kHz PhysX） | 局数 | 到达率 / 摔倒 | 交接误差 | 空中击球 `qstr` | 拍框 `frm` | 球路成功 `b_rel` | 恢复 `rel_rec` | 端到端 `REL_c5` | 端到端 `STR_c5` | 触网 `rnet` | 冻结审计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *零移动冻结基线 (`V33d` 上界参考)* | *128* | *—* | *0.0 cm* | *113 (88.3%)* | *—* | *—* | *106/113 (93.8%)* | *98 (76.56%)* | *86 (67.19%)* | *0* | *PASS* |
| 朴素移动 + `th=0.00s` 交接 (`paired_ablation`) | 32 | 32/32 / 0 | 2.2 cm / 0.9° | 6 (18.8%) | 3 | 6 (18.8%) | 1/6 | 1 (3.12%) | 0 (0.00%) | 3 | PASS |
| 朴素移动 + `th=1.40s` 交接 (`paired_ablation`) | 32 | 32/32 / 0 | 2.2 cm / 1.1° | 17 (53.1%) | 8 | 11 (34.4%) | 9/17 | 6 (18.75%) | 1 (3.12%) | 0 | PASS |
| `0A (v2_polish) + 0B (bridge_v1)` (`rhst+anc`) | 128 | 128/128 / 0 | 1.0 cm / 0.2° | 73 (57.0%) | 43 | 56 (43.8%) | 58/73 (79.5%) | 47 (36.72%) | 35 (27.34%) | 1 | PASS |
| `0A + 0B (bridge_v1) + shadow` (`keeph+anc`) | 128 | 128/128 / 0 | 1.0 cm / 0.2° | 80 (62.5%) | 33 | 50 (39.1%) | 57/80 (71.3%) | 42 (32.81%) | 38 (29.69%) | 1 | PASS |
| `0A + 0B (bridge_v1) + shadow + no_anc` | 128 | 128/128 / 0 | 1.0 cm / 0.2° | 80 (62.5%) | 36 | 60 (46.9%) | 55/80 (68.8%) | 50 (39.06%) | 40 (31.25%) | 1 | PASS |
| **`0A + 0B (bridge_v2_polish) + shadow + no_anc` (推荐)** | **128** | **128/128 (100%) / 0** | **2.0 cm / 0.1°** | **103 (80.47%)** | **17** | **73 (57.03%)** | **73/103 (70.87%)** | **57 (44.53%)** | **50 (39.06%)** | **0** | **PASS** |

- 在 12 个典型规范方向（零偏移、纯前、纯后、纯左、纯右、±25°偏航、四象限斜向、1.14 m 长斜向）中，推荐方案实现 **`12/12 (100%)` 空中击球**、**`11/12 (91.7%)` 直立落地恢复**、**`8/12 (66.7%)` 严格 Complete5**。

#### B. 场景二：`shifted_ball_and_robot_f128`（128 局来球场地平移 `Δx ∈ [-30, 0] cm, Δy ∈ [-50, +50] cm` + 机器人随机位移 `x ∈ [-35, +25] cm, y ∈ [-25, +25] cm, yaw ∈ [-25°, +25°]`，平均移动 `0.59 m`，最远 `1.11 m`）

| 方案（16 kHz PhysX） | 局数 | 到达率 / 摔倒 | 交接误差 | 空中击球 `qstr` | 拍框 `frm` | 球路成功 `b_rel` | 恢复 `rel_rec` | 端到端 `REL_c5` | 端到端 `STR_c5` | 触网 `rnet` | 冻结审计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0A + 0B (bridge_v1)` (`rhst+anc`) | 128 | 128/128 / 0 | 0.7 cm / 0.2° | 69 (53.9%) | 48 | 34 (26.6%) | 37/69 (53.6%) | 30 (23.44%) | 22 (17.19%) | 0 | PASS |
| `0A + 0B (bridge_v1) + shadow` (`keeph+anc`) | 128 | 128/128 / 0 | 0.7 cm / 0.2° | 91 (71.1%) | 28 | 42 (32.8%) | 53/91 (58.2%) | **38 (29.69%)** | **34 (26.56%)** | 0 | PASS |
| `0A + 0B (bridge_v1) + shadow + no_anc` | 128 | 128/128 / 0 | 0.7 cm / 0.2° | 92 (71.9%) | 27 | 43 (33.6%) | 45/92 (48.9%) | 33 (25.78%) | 30 (23.44%) | 0 | PASS |
| **`0A + 0B (bridge_v2_polish) + shadow + no_anc`** | **128** | **128/128 (100%) / 0** | **1.4 cm / 0.1°** | **104 (81.25%)** | **17** | **43 (33.59%)** | **50/104 (48.08%)** | **34 (26.56%)** | **31 (24.22%)** | **0** | **PASS** |

> **物理注记**：在 `shifted_ball_and_robot_f128` 中，即便球位后移 `20–30 cm`，推荐方案仍能准确移至最佳起跳点并实现 **`41/46 (89.1%)` 空中正手击球**；由于跳起扣球策略被严格冻结在标称 `x = 1.10 m` 的下压扣杀角度，远离球网 20–30 cm 下压击球自然存在一定球触网（`bnet = 49`）。在以横向移动为主的 `|Δx| ≤ 10 cm` 子集中，端到端严格成功率达到 `33.3%`（宽松 `35.6%`）。

---

## 4. 目录结构与关键文件

| 文件 / 目录 | 说明 |
| :--- | :--- |
| [`champion_registry.py`](./champion_registry.py) | 冠军策略注册表 + `FrozenJumpSpikeGuard`（SHA256 + `torch.equal` 冻结审计） |
| [`takeoff_planner.py`](./takeoff_planner.py) | `OptimalTakeoffPlanner`（最优起跳点规划、球网安全约束、因果 RK4 阻力弹道预测） |
| [`basic_locomotion_policy.py`](./basic_locomotion_policy.py) | `BasicLocomotionPolicy`（Subphase 0A 50D 全向移动 + Subphase 0B 55D 闭环助跑桥接） |
| [`move_and_jumpspike_env.py`](./move_and_jumpspike_env.py) | `MoveAndJumpSpikeEnv` + `TwoStageMoveAndJumpSpikeController`（两阶段状态机、时钟对齐、影子观测器预热） |
| [`train_basic_locomotion_ppo.py`](./train_basic_locomotion_ppo.py) | Subphase 0A 载重全向移动独立 PPO 训练脚本 |
| [`train_run_in_bridge_ppo.py`](./train_run_in_bridge_ppo.py) | Subphase 0B 闭环助跑桥接独立 PPO 训练脚本（支持 `--resume`） |
| [`eval_locomotion_only.py`](./eval_locomotion_only.py) | 32 方向全向 SE(2) 基础移动快速评测脚本 |
| [`eval_move_and_jumpspike.py`](./eval_move_and_jumpspike.py) | 单场景/多套件端到端 16 kHz PhysX 评测脚本 |
| [`run_parallel_benchmarks.py`](./run_parallel_benchmarks.py) | 256 通道并行官方 `FIXED128` 16 kHz 评测脚本 |
| [`tests/test_move_and_jumpspike_cpu.py`](./tests/test_move_and_jumpspike_cpu.py) | 纯 CPU 单元测试（7 项测试覆盖冻结审计、规划器、全向指令、时钟对齐与 0A/0B 状态机） |
| [`runs/loco_ppo_v2_polish/basic_locomotion_best.pt`](./runs/loco_ppo_v2_polish/basic_locomotion_best.pt) | **推荐 Subphase 0A 全向基础移动权重** |
| [`runs/run_in_bridge_v2_polish/run_in_bridge_best.pt`](./runs/run_in_bridge_v2_polish/run_in_bridge_best.pt) | **推荐 Subphase 0B 闭环助跑桥接权重（1 kHz 精调）** |
| [`runs/run_in_bridge_v1/run_in_bridge_best.pt`](./runs/run_in_bridge_v1/run_in_bridge_best.pt) | Subphase 0B 闭环助跑桥接权重（500 Hz 对比版） |
| [`runs/g0_nom_ref_16khz_0_200.npz`](./runs/g0_nom_ref_16khz_0_200.npz) | 16 kHz 标称 `t = 0.00..2.00 s` 起跳准备参考轨迹 |
| [`runs/official_f128_v2_shadow_noanc_16khz/summary.json`](./runs/official_f128_v2_shadow_noanc_16khz/summary.json) | 推荐方案官方 16 kHz `FIXED128` 完整汇总与冻结审计 |

---

## 5. 复现命令

### 5.1 运行纯 CPU 单元测试（< 1 秒）

```bash
/home/autodrive/Isaac/env_isaaclab/bin/python -m pytest -v \
  /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/tests/test_move_and_jumpspike_cpu.py
```

### 5.2 运行 32 方向全向基础移动评估

```bash
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
QUADSMASH_G07_EXECUTION_ROOT=/home/autodrive/LZQW/unitree_smash \
XDG_CACHE_HOME=/home/autodrive/Isaac/cache \
XDG_DATA_HOME=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/data \
XDG_CONFIG_HOME=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/config \
TMPDIR=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/tmp \
/home/autodrive/Isaac/env_isaaclab/bin/python -u \
  /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/eval_locomotion_only.py \
  --locomotion-ckpt /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/loco_ppo_v2_polish/basic_locomotion_best.pt \
  --output /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/loco_eval_repro \
  --headless --kit_args=--renderer/multiGpu/enabled=false
```

### 5.3 运行官方锁定 16 kHz (`6.25e-5 s`) 端到端 `FIXED128` 基准测试（推荐配置）

```bash
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
QUADSMASH_G07_EXECUTION_ROOT=/home/autodrive/LZQW/unitree_smash \
XDG_CACHE_HOME=/home/autodrive/Isaac/cache \
XDG_DATA_HOME=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/data \
XDG_CONFIG_HOME=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/config \
TMPDIR=/home/autodrive/Isaac/tmp/move_jumpspike_isolated/tmp \
nice -n 10 /home/autodrive/Isaac/env_isaaclab/bin/python -u \
  /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/run_parallel_benchmarks.py \
  --mode official_f128_combined \
  --locomotion-ckpt /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/loco_ppo_v2_polish/basic_locomotion_best.pt \
  --run-in-bridge-ckpt /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/run_in_bridge_v2_polish/run_in_bridge_best.pt \
  --t-handoff-init 2.00 \
  --align-yaw-to-nominal \
  --arm-prepose-mode neutral \
  --no-goal-anchor \
  --episode-length-s 15.0 \
  --output /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/official_f128_repro \
  --headless --kit_args=--renderer/multiGpu/enabled=false
```

### 5.4 从头重训基础移动策略（Subphase 0A 与 Subphase 0B，完全不碰冻结跳起扣球权重）

```bash
# 1) 训练 Subphase 0A 载重全向基础移动策略 (50D -> 12D)
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
QUADSMASH_G07_EXECUTION_ROOT=/home/autodrive/LZQW/unitree_smash \
/home/autodrive/Isaac/env_isaaclab/bin/python -u \
  /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/train_basic_locomotion_ppo.py \
  --output /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/loco_ppo_repro \
  --headless --kit_args=--renderer/multiGpu/enabled=false

# 2) 训练 Subphase 0B 闭环助跑桥接策略 (55D -> 12D)
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
QUADSMASH_G07_EXECUTION_ROOT=/home/autodrive/LZQW/unitree_smash \
/home/autodrive/Isaac/env_isaaclab/bin/python -u \
  /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/train_run_in_bridge_ppo.py \
  --ref-npz /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/g0_nom_ref_16khz_0_200.npz \
  --output /home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike/runs/run_in_bridge_repro \
  --headless --kit_args=--renderer/multiGpu/enabled=false
```
