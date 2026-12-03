# 2026-12-03 真机实测任务单（给笔记本端 Antigravity 与现场操作员）

> **致笔记本端 Antigravity（`lzqw-Inspiron-7591` / `~/quadsmash_real_test`）**：
> 本文件为**今日最新真机实测总任务单**（对应最新同步代码 commit `cf98990+`）。完整技术参数与历史实测记录见同目录 `HANDOVER.md`（第 12–14 节）及 `REAL_TEST_GUIDE_CN.md`。
> **核心原则**：在执行任何 `--mode live` / `--mode intercept` 电机上电指令前，**必须**先通过 `./run_probe.sh` 核对硬件状态，并与现场操作员逐项确认场地净空、保护绳与急停遥控就位；**严禁未经现场确认擅自发力起跳**。

---

## 0. 当前已完成基线（切勿重复踩坑）

- **2026-12-01 真机已验收通过**：
  - 测试工程 3 小范围移动：`stage8_trot_inplace`、`stage8a`（`+0.758 m`, 横偏 `-0.7 cm`）、`stage8b`（`(+0.765, +0.331) m`, Y 误差 `0.9 cm`），默认对称 `cpg_ik` 步态全项 PASS。
  - 测试工程 1 高跳阶梯：`stage5a`（`24.7 cm`）、`stage5b`（`25.7 cm`）、`stage6a`（`37.0 cm`, 最大倾角 `12.07°`）、`stage6b`（`43.6 cm`, 最大倾角 `13.88°`, 12 电机总力矩峰值 `279.8 Nm` 持续 `≤ 40 ms`）全项 PASS。
- **已查明的硬件红线（必须牢记）**：
  - **69%-SoC Go2 电池 BMS `I²t` 边界**：`stage7a` 叠加 `tau_ff` 在 `69%` 电量下使 `233–273 Nm` 持续 `60 ms` 会触发 BMS 过流断电。**今日新程序（Stage 9 & Stage 10）已全部强制 `tau_ff = 0.0 Nm`，且 Stage 10 内置 100 Hz 实时 BMS 脉冲护栏（`Go2BMS69SoCGuardNumpy`），请勿在低电量重复测试 Stage 7A/7B**。
- **本机已完成部署校验（已通过离线自检）**：
  - 纯 NumPy 单元测试 `71 passed, 3 skipped`（零 PyTorch）；全 18 阶段 `./run_dry_run_all.sh` 全部 PASS（`Stage 10A/10B/10C p99 = 0.27 ms`）；
  - Isaac Sim 6.0.1 有头 RTX 效果视频均已同步至 `sim2real_runs/showcase/`，上机前可直接播放预览预期动作：
    - `05_test_eng5_step22b_adv_jump_showcase.mp4`（今日主测：新版 Step 22b 进阶三档定向斜跳扣球）
    - `04_test_eng4_approach_jump_showcase.mp4`（加测可选：移动 + 稳姿落脚 + 高跳扣杀）

---

## 1. 上机前必做：硬件连接与只读体检（Step 0）

插好 Go2 有线 USB 网卡（`enx9c69d36ff46a`，静态 IP `192.168.123.99/24`）与 PiPER USB-CAN（`can0`），然后执行：

```bash
cd ~/quadsmash_real_test
./bringup_can0.sh     # 拉起 can0 @ 1 Mbps（每次重启或重插 USB-CAN 后必跑）
./run_probe.sh        # 纯只读诊断（零电机驱动），输出 last_probe.json
```

**上电放行门禁（全部满足方可进入实测）**：
- [ ] Go2 电量 **`≥ 65%`**（如要连测测试工程 4 移动+起跳，建议 **`≥ 70%`**）；
- [ ] Go2 12 路电机最高温度 **`< 50°C`**；
- [ ] PiPER 状态 `NORMAL / STANDBY / Error 0`，球拍安装牢固且**绝对不发标零指令**；
- [ ] 场地为 **`≥ 2.5 m × 2.5 m`** 高摩擦防滑胶垫，机器人左侧与后侧预留 **`≥ 0.8 m`** 净空（测 `Stage 9` 时靠后放置、前方预留 **`≥ 1.2 m`**）；
- [ ] **上方松弛保护绳已挂牢**，且现场人员手持 Go2 急停遥控器（`L2+B / L1+L2 / Start` 随时急停；键盘 `SPACE / ESC / Ctrl+C` 与 `./emergency_stop.sh` 同效）。

---

## 2. 今日主任务：测试工程 5 — 新版 Step 22b 进阶三档定向斜跳扣球（`Stage 10A → 10C → 10B`）

> **来源与目标**：冻结 `E2_clean_move_highjump_c5` `step22b_grand_champion.pt` 纯 NumPy 真机移植（当前先不管新旧建模差异），带来五大升级：三档高点专家轨迹融合、着地窗口定向斜向起跳、100 Hz 实时 69%-SoC BMS 护栏（`tau_ff = 0`）、因果 `settle_kd = 1.45` 无反弹落地、以及修复 PiPER 仿真 `4.45x` 超限至真机洁净 `0.60–0.73x` 的真 0g 最高点扣杀（500 Hz + 2000 Hz 压测 **36/36 = 100%**）。

### Rung 1（首测推荐）：`stage10a_adv_highz_smash` — Step 22b 垂直高点起跳扣杀（`4.8 s`）
- **预期表现**：四脚齐离地 `~38–41 cm`、滞空 `~0.48–0.53 s`、拍心高 `~1.68–1.71 m`（拍顶 `~1.80 m`）、着陆倾角 `< 6°`、终态倾角 `< 1°`、`sum(|tau_est|) ~ 200 Nm`（`>230 Nm` 连续 `0 ms`）。
- **执行命令**：
  ```bash
  ./run_stage10_adv_jump_smash.sh
  ```
- **过关检查（通过后再进 Rung 2）**：读取 `live_logs/<ts>_stage10a_adv_highz_smash_summary.json` 与 `.npz`，确认：无摔倒、无软件急停、最高温度 `< 55°C`、BMS 无掉线/无过流、落地平稳直立。

### Rung 2：`stage10c_oblique_back_highz` — 高球后撤斜跳扣杀（`-X` 远离球网，`5.0 s`）
- **预期表现**：起跳着地窗自动施加前扫大腿与前小腿增刚推离，机身在升至高点的同时**向后远离球网约 `8–12 cm`**，空中高位扣杀后平稳落地（仿真着陆倾角 `1.2°–4.6°`）。
- **场地提醒**：确认机器人**正后方留有 `≥ 0.8 m`** 胶垫净空与保护绳余量。
- **执行命令**：
  ```bash
  ./run_stage10_adv_jump_smash.sh --stage stage10c_oblique_back_highz
  ```
- **过关检查**：核对 `live_logs/` 俯仰角、滞空时间、后撤方向体验是否顺滑、无后仰失衡。

### Rung 3：`stage10b_oblique_left_smash` — 定向左偏斜跳 + 空中偏航扣杀（`+Y` 左跳，`5.0 s`）
- **预期表现**：起跳着地窗四髋协同侧向剪切 + 对侧右腿小腿抗滚转，机身居中起跳（`J1_ready = 0°`）并**向左斜跳约 `6–10 cm`**，腾空 0g 段偏航左扣（`J1 = +31°`），落地依靠单侧小腿支撑与 `settle_kd = 1.45` 快速水平扶正（仿真着陆倾角 `4.6°–6.0°`）。
- **场地提醒**：确认机器人**正左侧留有 `≥ 0.8 m`** 胶垫净空，且保护绳可随行略向左移动。
- **执行命令**：
  ```bash
  ./run_stage10_adv_jump_smash.sh --stage stage10b_oblique_left_smash
  ```
- **过关检查**：核对 `live_logs/` 横滚峰值（目标 `< 18°`）、落地扶正时间、左移效果与 PiPER 偏航扣杀净空。

### Rung 4（可选进阶）：3D 来球目标实时自适应模式（`--mode intercept`）
- 仅在 `10A / 10C / 10B` 全部稳定通过后可选测试；支持通过外部 UDP 3D 目标动态切换三档跳高、左/右/后撤斜跳方向与 3D 扣杀姿态：
  ```bash
  # 终端 1（真机待命监听）
  ./run_stage10_adv_jump_smash.sh --mode intercept --stage stage10b_oblique_left_smash --target 0.28,0.14,1.36
  # 终端 2（现场确认就位后发送一次模拟触发）
  .venv/bin/python sim2real_test/send_intercept_trigger.py --mode trigger --target 0.28,0.14,1.36
  ```

---

## 3. 顺带可选任务：测试工程 4 — 移动 + 稳姿落脚门控 + 高跳扣杀（`Stage 9A → 9B`）

如现场体力、电量（`≥ 70%`）与电机温度（`< 50°C`）充裕，可一并验收此前已通过 **48/48 (100%)** 压测的移动+起跳闭环（机器人靠后放，**前方预留 `≥ 1.2 m`、左侧 `≥ 0.8 m`**，保护绳需可随行前移 `+0.7 m`）：

```bash
# Rung 1：+0.65 m 直线逼近 -> 零剪切 IK 落脚门控 -> Stage 6A 高跳扣杀 (8.8 s)
./run_stage9_approach_jump.sh

# Rung 2（9A 稳健后再测）：前移 + 左移 + 弧线对准 -> 门控落脚 -> Stage 6B 高跳扣杀 (12.0 s)
./run_stage9_approach_jump.sh --stage stage9b_omni_jump_smash
```
- **内置安全保障**：若行走结束时倾斜 `> 7.5°` 或未刹停，预起跳安全门控会自动转入 `JUMP_ABORTED_STAND` 原地稳站，绝不带歪硬跳。

---

## 4. 现场实测遥测分析与安全微调指引（笔记本端 Antigravity 必读）

每次实机跑完 **1 轮** 后，请立刻分析最新 `live_logs/<ts>_<stage>.npz`（可用 `.venv/bin/python` 写一行脚本打印：滞空时长、起跳/落地俯仰与横滚峰谷值、终态倾角、Go2 12 电机 `sum(|tau_est|)` 峰值与 `>230 Nm` 连续毫秒数、最高电机温度、是否触发 BMS 限幅）。

**允许的保守微调范围（仅在实测遥测显示需要、且征得操作员同意后修改 `sim2real_test/advanced_jump_smash_controller.py`，改后必跑 `pytest` + `--mode dry-run`）**：
1. **空中略后仰 / 略低头**：微调 `rl_push_front_calf_bias_rad`（默认 `0.10–0.11`，调整步长 `±0.02`，范围 `[0.06, 0.16]`；增大减低头/抑后仰方向以实测倾角验证为准）。
2. **`10B` 侧跳滚转偏大或左移幅度需微调**：可保守调小 `lat_hip_rad`（如 `0.072 → 0.055`）或微调对侧抗滚转 `lat_calf_bias_rad`（`0.068 ± 0.015`）。
3. **`10C` 后撤幅度需微调**：保守调整 `back_fthigh_rad`（默认 `-0.105`，范围 `[-0.12, -0.06]`）与 `back_front_calf_bias_rad`（默认 `0.050`）。
4. **电量偏低 / 触及 BMS 限幅**：若 `sum(|tau_est|)` 实测超过 `225 Nm` 触发降 `Kp`，属正常保护，可小幅下调 `max_push_kp`（如 `40.5 → 38.5`）或充电至 `≥ 80%`。

**绝对红线（严禁触碰）**：
- ❌ 严禁把 `go2_tau_ff_nm` 改成非零（防止低电量触发 BMS `I²t` 断电）；
- ❌ 严禁修改既有 `Stage 0–8B` 参数及 `hardware_contract.py` 中的 Go2/PiPER 轴序与零偏；
- ❌ 严禁向 PiPER 发送任何重新标零（zero calibration）指令；
- ❌ 严禁在 Go2 温度 `≥ 60°C` 或未挂保护绳时起跳；
- ❌ 每次动作结束并直立稳站后，按 `ENTER` 或遥控 `L2+A` 温和缓趴；**关电源前务必托住 PiPER 球拍防止掉电砸机**。

---

## 5. 测试结束收尾与回传工作站

测试完成后，请笔记本端 Antigravity 完成以下归档：
1. 将今日每轮实测数据（阶段、日志时间戳、滞空、离地/高度估计、最大俯仰/横滚、终态倾角、斜跳位移观察、12 电机总力矩峰值及 `>230 Nm` 时长、电机温升、是否 PASS）追加写入 `sim2real_test/LAPTOP_HANDOVER.md`（第 14.4 节）；
2. 将新增 `sim2real_test/live_logs/20261203_*` 与更新后的 `LAPTOP_HANDOVER.md`（如有微调连同代码与单测结果一并）提交并推送至 `origin/real-robot-test-sync`，方便工作站端同步分析与复盘。
