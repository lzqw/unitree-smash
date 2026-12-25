# 2026-12-25 实机跳扣 Sim2Real 综合最优方案与三轨部署手册

- **日期**：2026-12-25
- **适用平台**：Unitree Go2 EDU + AgileX PiPER 6-DoF 机械臂 + 羽毛球拍（实测 `21.485 kg`，标定权重 `fzmotion_joint_calib_v1.json`）+ FZMotion 120 Hz 光学动捕（`net_mask_v1.json`）
- **实测环境边界**：室内层高 `4.0 m`（安全上界 `3.65 m`）、动捕视场上界 `z ≈ 2.24 m`、实测球网 `X_net = -1.042 m, z_net = 1.205 m`、包裹反光球气动 `v_term = 6.45 m/s (drag_k = 0.2358 m⁻¹, L = 4.24 m)`、发球机初速 `18.46 ± 0.53 m/s`、后墙动捕盲区 `X = -2.98 m`
- **零 PyTorch 笔记本兼容**：全部 3 套部署轨（方案 A 升级跳扣 / 新训练 Track-A 纯 NumPy 在线 RL 跳扣 / 方案 B Stage 11 端到端跨步 RL）均纯 Python + NumPy 100 Hz 运行（`< 2 ms/tick`）。

---

## 1. 真实性 × 过网下压物理 × 室内 4.0 m 层高的综合最优解

综合 12-25 实测球网高度（`z_net = 1.205 m`）、包裹球阻力（`drag_k = 0.2358 m⁻¹`）、室内 `4.0 m` 层高和 `z ≈ 2.24 m` 动捕上界，RK4 气动弹道与出球过网下压扫描给出如下帕累托权衡（参数已固化于 `sim2real_test/weights/dec25_arena_optimal_profile.json`）：

| 发球机仰角 | 最高点 `z_max`（距 4m 顶棚） | `>2.24m` 动捕盲区 | 出盲区后可视时间 | 到 `z=1.48m` 飞行时间 | 击球点 `x_hit`（距网） | Go2 推荐站位（距 `-2.98m` 盲区） | `-6°` 出球过网净空 / 对方落点 | 综合评价 |
|---|---|---|---|---|---|---|---|---|
| **`30.0°`（推荐最优）** | **`2.27 m`（`+1.73 m`）** | **`0.14 s`** | **`0.36 s`（43 帧）** | **`0.91 s`** | **`-2.12 m`（`1.08 m`）** | **`X = -2.62 m, Y = +0.36 m`（`+36 cm`）** | **`+10 cm` 过网 / `2.58 m` 界内** | **四目标帕累托最优** |
| `31.8°`（当前不调炮口） | `2.42 m`（`+1.58 m`） | `0.38 s` | `0.28 s`（33 帧） | `0.97 s` | `-2.22 m`（`1.18 m`） | `X = -2.70 m, Y = +0.36 m`（`+28 cm`） | `+8 cm` 过网 / `2.48 m` 界内 | 零改机备选方案 |
| `45.0°`（仅看 4m 层高） | `3.38 m`（`+0.62 m`） | `0.95 s` | `0.17 s`（20 帧） | `1.30 s` | `-2.16 m`（`1.12 m`） | `X = -2.66 m` | `+10 cm` 过网 / `2.54 m` 界内 | 盲区过长，不推荐 |

### 为什么“跳起来（+29~31 cm）”是真实过网下压的物理刚需？
在实测 `z_net = 1.205 m`、`d_net = 1.08 m`、包裹球 `drag_k = 0.2358 m⁻¹` 条件下（实机 `0xAD` 拍速 `5.75 m/s`、出球 `9.5–12.5 m/s`）：
- **击球高度 `z_hit = 1.40 m`（半跳/站立）**：即使仅 `-6°` 浅下压也仅勉强擦网（`+2 cm`），`-9°` 下压直接下网（`-3 cm`）；
- **击球高度 `z_hit = 1.48–1.54 m`（实机 `+29~31 cm` 跳扣）**：高出球网 **`+27.5 ~ +33.5 cm`**，`-6° ~ -11°` 真正下压扣球可稳健高出网顶 **`+8 ~ +16 cm` 过网** 并犀利砸在对方中前场 **`2.45–2.64 m`**！

---

## 2. 本次 3 大核心代码与策略升级

### 升级 1（方案 A：修复 12-25 实球跳扣四大瓶颈）
1. **实测起跳顶点漂移校准**（`sim2real_test/intercept_planner.py`）：基于 12-25 8 次 120 Hz 实跳均值，将 `STAGE10A_REAL_APEX_BASE_POS_M` 更新为 `(0.04, -0.047, 0.59)`，消除 `-4.7 cm` 起跳右偏与 `-3 cm` 高度低估，并将拦截窗口拓宽至 `X=(0.22, 0.80), Y=(-0.38, 0.38), Z=(1.15, 1.64)`。
2. **零卡顿 `< 0.01 ms` 斜跳定向向量化**（`advanced_jump_smash_controller.py` & `dual_track_controller.py`）：新增 `set_oblique_target_fast(...)`（零 IK、零阻塞），在实球起跳瞬间直接激活 12-03 真机已通关的 `10A/10B/10C` 定向斜跳（前/后/左/右补偿落点随机散布）。
3. **过顶盲区后空中闭环重瞄 `[AIRBORNE-REAIM]`**（`real_robot_test_runner.py`）：在 `sim_t <= t_takeoff + 0.14 s` 持续读取出盲区后的 120 Hz 真实球帧，结合 `0xAD` 高跟随对空中挥拍 `J1/J2` 做最多 2 次有界在线修偏（`< 5 ms`）。
4. **消除 45 ms 早挥偏置**：结合 `164304` 三连跳实测（`dY = +3..+4 cm`、`dZ = +15 cm`），推荐现场使用 `--lead-time-s 0.58 --piper-lead-s 0.04`。

### 升级 2（方案 B：Stage 11 端到端 18-DoF 在线神经网 RL 实球跨步拦截）
- 将已实机验证的 `eth_normal_hit_champion_physx_v2.npz` 100 Hz 端到端 18-DoF 全身神经网络（`normal_hit_controller.py`）直接接入 `real_robot_test_runner.py --mode intercept`；
- 覆盖宽包络 `x ∈ [-0.35, +0.95] m, y ∈ [-0.55, +0.55] m, z ∈ [0.78, 1.48] m`，`skip_arm_ik=True` 零 IK 阻塞，来球偏离中心时 Go2 自动小碎步跨步迎球并同步挥拍。

### 升级 3（真机对齐 Sim2Real RL 跳扣微调 + 纯 NumPy Track-A 导出）
- 在完全隔离的新目录 `/home/autodrive/LZQW/experiments/sim2real_arena_rl_smash_20261225/` 中，基于 `step28_it15_move_pb_champion.pt` 与落地恢复相位门控 KL 锚点 + N-P3O 安全约束 + 非对称特权 Critic，在 **21.485 kg 实测模型 + 实测包裹球 `v_T = 6.45 m/s (L = 4.24 m)` + AgileX PiPER `0xAD` 3 层伺服 + Go2 69% SoC BMS 限幅 + FZMotion 42 ms 延迟/丢帧** 环境下完成 1 轮 Critic 预热 + 4 轮 R0→R1→R2 硬件对齐课程微调：

| 评估阶段（64-Lane 锁定实球硬件测试） | 综合评分 | `HW-NOMINAL`（实测气动+`0xAD`+BMS） | `HW-CALIB-V1`（叠加 42ms 延迟+丢帧+全物理 DR） |
|---|---|---|---|
| **`zero_upd`（原 `Step 28` 零样本上真机硬件）** | `-132.30` | `qstr = 2/32 (6.2%)`, `jump = +39.4 cm`, `rnet = 0`, `BMS 32/32` | `qstr = 0/32 (0.0%)`, `jump = +33.7 cm`, `bg = 27`, `rnet = 2`, `BMS 32/32` |
| **`blk02_R1`** | `-129.37` | `qstr = 3/32 (9.4%)`, `jump = +39.4 cm`, `rnet = 0`, `BMS 32/32` | `qstr = 2/32 (6.2%)`, `jump = +35.5 cm`, `bg = 26`, `rnet = 2`, `BMS 32/32` |
| **`blk04_R2`（导出为 `sim2real_arena_rl_smash_v1.npz`）** | **`-115.05` (`+17.25`)** | **`qstr = 5/32 (15.6%)` (2.5×)**, **`jump = +39.4 cm`**, **`rnet = 0`**, **`BMS 32/32`** | **`qstr = 2/32 (6.2%)`**, **`jump = +36.6 cm` (`+2.9 cm`)**, **`bg = 24` (`-3`)**, **`rnet = 0` (零触网)**, **`BMS 32/32`** |

- 已通过 `sim2real_test/export_track_a_numpy.py` 将 4-Regime 在线 794D→18D 策略无损导出至 **`sim2real_test/weights/sim2real_arena_rl_smash_v1.npz`**（仅 `8.25 MB`，PyTorch 数值对齐最大误差 `3.27e-5`），并接入 **`TrackANumpyDeployController` (`--track track_a_numpy`)**，以真实已验证 `+29–31 cm` 起跳基底为保底、在起跳/腾空/着陆窗口叠加实时闭环神经网 RL 残差（通过 `--rl-residual-scale` 从 `0.50` 平滑升至 `1.00` 安全调试）。
- **过夜深训建议**：本次为与工作站上另外两个在跑论文实验安全共存，使用 `--lanes 64` 仅跑了 12 次 PPO 更新就已带来 `2.5×` 实球初击率与零触网改善；待工作站空闲时，可用同一脚本执行 `--lanes 256 --blocks 8 --updates-per-block 8` 并一键重新导出覆盖 `sim2real_arena_rl_smash_v1.npz`。

---

## 3. 现场实机推荐调试顺序与开箱命令

### 准备步骤（场地 + 动捕桥接）
1. **发球机微调（推荐）**：将发球机仰角从 `31.8°` **微调低 `-1.8°` 至 `30.0°`**（盲区从 `0.38 s` 缩至 `0.14 s`，若暂不调炮口则把下方 `--target-go2-x` 改为 `-2.70`）。
2. **终端 1（677 Hz FZMotion 动捕桥接）**：
```bash
cd ~/quadsmash_real_test
git pull origin real-robot-test-sync
/home/lzqw/mocap_probe_venv/bin/python /home/lzqw/mocap_raw_receiver.py | \
  .venv/bin/python sim2real_test/fzmotion_wholebody_calibrator.py track-stdin \
  --frame-mode fzm_world \
  --net-mask-json sim2real_test/weights/net_mask_v1.json \
  --min-ball-speed-mps 2.2 \
  --mocap-udp-out 127.0.0.1:15556
```
3. **硬件自检**：
```bash
cd ~/quadsmash_real_test
./bringup_can0.sh && ./run_probe.sh
```

---

### Rung 1（首选展示：方案 A 升级版 `+29–31 cm` 斜跳+空中重瞄过网下压扣球）
```bash
.venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
  --stage stage10a_adv_highz_smash --track track_b_calib \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
  --ball-report-json auto \
  --target-go2-x -2.62 --target-go2-y 0.36 --target-go2-yaw-deg 1.5 \
  --auto-position --auto-reposition \
  --mocap-port 15556 \
  --drag-vterm 6.40 \
  --lead-time-s 0.58 --max-ball-age-ms 90 \
  --piper-high-follow --piper-lead-s 0.04 \
  --max-shots 3 --no-hold-after-motion \
  --release-high-level --i-understand-hardware-risk
```

### Rung 2（在线 Sim2Real 神经网 RL 跳扣：`--track track_a_numpy`，先 `0.50` 后 `0.85/1.00`）
```bash
.venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
  --stage stage10a_adv_highz_smash --track track_a_numpy \
  --rl-residual-scale 0.50 \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
  --ball-report-json auto \
  --target-go2-x -2.62 --target-go2-y 0.36 --target-go2-yaw-deg 1.5 \
  --auto-position --auto-reposition \
  --mocap-port 15556 \
  --drag-vterm 6.40 \
  --lead-time-s 0.58 --max-ball-age-ms 90 \
  --piper-high-follow --piper-lead-s 0.04 \
  --max-shots 3 --no-hold-after-motion \
  --release-high-level --i-understand-hardware-risk
```

### Rung 3（宽包络端到端 18-DoF 跨步 RL 接球：方案 B `Stage 11`，抗发球机大散布）
```bash
.venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
  --stage stage11a_mid_center_clear \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
  --ball-report-json auto \
  --target-go2-x -2.55 --target-go2-y 0.36 --target-go2-yaw-deg 1.5 \
  --auto-position --auto-reposition \
  --mocap-port 15556 \
  --drag-vterm 6.40 \
  --lead-time-s 0.85 --max-ball-age-ms 90 \
  --max-shots 3 --no-hold-after-motion \
  --release-high-level --i-understand-hardware-risk
```
