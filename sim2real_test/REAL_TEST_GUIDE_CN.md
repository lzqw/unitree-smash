# QuadSmash 真机实测速查操作手册（Laptop 端）

本手册汇总 **`~/quadsmash_real_test`** 中全部已验证的 **纯 NumPy、零 PyTorch、零动捕** 真机测试程序、参数依据、安全前置检查、分阶段启动命令、急停方式及仿真演示视频路径。

> 更详细的底层架构、历史实测记录与调参说明请见同目录 [HANDOVER.md](./HANDOVER.md)（链接至 `sim2real_test/LAPTOP_HANDOVER.md`）与 `sim2real_test/reports/` 下的全部 500 Hz / 2000 Hz 压测报告。

---

## 1. 上机前必做准备（纯只读，零动作）

```bash
cd ~/quadsmash_real_test

# 1. 如笔记本重启或重新插拔过 USB-CAN，先拉起 PiPER CAN (1 Mbps)
./bringup_can0.sh

# 2. 检查有线直连 Go2 的 USB 网卡（默认 enx9c69d36ff46a，静态 IP 192.168.123.99/24）
#    如刚接上网线未自动激活，可执行：nmcli con up "Wired connection 1"
ip -br addr show enx9c69d36ff46a

# 3. 双端只读健康探针（读取电量、电机温度、IMU 姿态、PiPER 状态，不发任何运动指令）
./run_probe.sh
cat last_probe.json

# 4. 离线全阶段 Dry-Run 自检（覆盖 Stage 1 ~ Stage 9B 共 15 阶段，零电机驱动，验证 p99 < 1 ms）
./run_dry_run_all.sh
```

### 上机红线检查清单（逐项确认后再跑 `--mode live`）
1. **保护与场地**：
   - 原地挥拍 / 高跳测试（Stage 1 ~ 7B）：高摩擦防滑橡胶垫 `≥ 2.5 m × 2.5 m`，上方松弛保护绳挂牢（Stage 7A/7B 务必使用高强度保护绳）。
   - 小范围移动测试（Stage 8A / 8B）：平整防滑垫 `≥ 2.5 m × 2.5 m`，机器人**前方预留 `≥ 1.2 m`、左侧预留 `≥ 0.8 m`** 净空，确保网线与保护绳随行不拽拉。
2. **机器人硬件状态**：
   - Go2 电量：`≥ 60%`（测试工程 2 满载高跳 Stage 7A/7B 建议 `≥ 70%`）；
   - Go2 电机温度：最高温 `< 55°C`（Stage 7A/7B / Stage 8A/8B 建议 `< 50°C`）；
   - PiPER 上电且 `can0` 为 `UP (1 Mbps)`，球拍紧固无松动，严禁执行机械臂重新标零。
3. **急停随时在手（四通道 10 ms 级响应）**：
   - **Go2 无线遥控器**：`L2+B`、`L1+L2` 或 `Start` → 立即 Go2 纯阻尼停机 + PiPER 原地锁死；
   - **键盘单键**：`SPACE` / `ESC` / `Ctrl+C` → 立即急停；
   - **独立急停命令**：另开终端执行 `./emergency_stop.sh`；
   - **动作结束后缓趴**：动作完成后机器人保持平稳站立，按键盘 `ENTER` 或遥控器 `L2+A` 执行 2.5 s 温和缓趴。

---

## 2. 全工程阶段总览与启动命令

| 测试工程 / 阶段 | 一键启动命令（在 `~/quadsmash_real_test` 下执行） | 核心能力与任务内容 | 仿真压测表现（20.71 kg 满载） |
| :--- | :--- | :--- | :--- |
| **单部件校验 0.5A** | `./run_stage0a_piper_only.sh` | 仅慢速测 PiPER 就绪位与球拍净空（Go2 不动） | 已实机验收 |
| **单部件校验 0.5B** | `./run_stage0b_go2_stand.sh` | 仅测 Go2 温和起身 → 稳站 → 缓趴（不跳、不动臂） | 已实机验收 |
| **基础动作流 Stage 1** | `./run_stage1_live.sh` | 原地稳站 + PiPER 高位挥拍 | 已实机验收（倾角 `1.5°`） |
| **基础动作流 Stage 2** | `./run_stage2_live.sh` | 低幅缓冲小跳 + 挥拍 + 恢复 | 已实机验收（倾角 `1.4°`） |
| **基础动作流 Stage 3** | `./run_stage3_live.sh` | 基准起跳 + 空中挥拍 + 落地直立恢复 | 已实机验收（离地 `~20 cm`） |
| **路线 B1 Stage 4** | `./run_stage4_intercept.sh` | 外部触发（按键 `t` / 遥控 `R1` / UDP `15555`）+ 3D 目标自适应拦击 | 已实机 **8/8** 零摔倒验收 |
| **测试工程 1 · 方案 A (5A)** | `./run_stage5_high_jump.sh` | 高跳阶梯 Rung 1（基于 Stage 3/4 底座，动态推力 Kp） | 离地 `29–34 cm`，拍顶 `~1.76 m` |
| **测试工程 1 · 方案 A (5B)** | `./run_stage5_high_jump.sh --stage stage5b_max_jump` | 高跳阶梯 Rung 2（5A 稳健后再升档） | 离地 `31–37 cm`，拍顶 `~1.78 m` |
| **测试工程 1 · 方案 B (6A)** | `./run_stage6_rl_v33d.sh` | 冠军 V33d RL 混合高跳 Rung 1（72% 行程，着陆极稳） | 离地 `36–40 cm`，着陆倾角 `~2°` |
| **测试工程 1 · 方案 B (6B)** | `./run_stage6_rl_v33d.sh --stage stage6b_rl_v33d_max` | 冠军 V33d RL 混合高跳 Rung 2（80% 行程） | 离地 `43–46 cm`，拍顶 `~1.78 m` |
| **测试工程 2 · 解除限制 (7A)** | `./run_stage7_unleashed.sh` | 100% V33d 行程 + 前腿领先 `LowCmd.tau` 前馈 + 零反弹缓冲 | **80/80 零摔倒**；离地 `46–55 cm` |
| **测试工程 2 · 物理极限 (7B)** | `./run_stage7_unleashed.sh --stage stage7b_limit_max` | 20.71 kg 满载逼近硬件包络物理天花板（7A 稳健后再测） | **80/80 零摔倒**；离地 `51–59 cm`，拍顶 `1.78–1.90 m` |
| **测试工程 3 · 原地踏步 (8-0)** | `./run_stage8_small_walk.sh --stage stage8_trot_inplace` | **实机首测推荐**：2.0 Hz 对称对角 CPG+IK 原地踏步（3.8 s），先验四足/后腿 5.5–6.5 cm 离地不拖沓 | 纯 NumPy `p99 < 0.3 ms`；100% 左右对称 |
| **测试工程 3 · 直线移动 (8A)** | `./run_stage8_small_walk.sh` | 零动捕纯机载对称 CPG+IK 行走：前移 `+0.85 m` 并平滑四足站停（6.8 s；可选 `--walk-gait-mode mlp`） | 真机满载刚度 `Kp=45/55`；无后腿拖地死锁 |
| **测试工程 3 · 全向机动 (8B)** | `./run_stage8_small_walk.sh --stage stage8b_walk_omni_maneuver` | 前移 `0.58 m` → 左移 `0.34 m` → 弧线偏航 `+22°` → 回正落位站停（11.0 s） | 已实机验收（Y 误差 `0.9 cm`，倾角 `≤ 4.6°`） |
| **测试工程 4 · 前进+高跳 (9A)** | `./run_stage9_approach_jump.sh` | **移动+起跳首测推荐**：`+0.65 m` 对称 CPG+IK 逼近 → 零剪切 IK 落脚门控 → 防 BMS 过流 Stage 6A 高跳扣杀（8.8 s） | **48/48 全通关**；离地 `31–35 cm`（实机预期 `~37 cm`），终倾 `≤ 1.0°` |
| **测试工程 4 · 全向+扣杀 (9B)** | `./run_stage9_approach_jump.sh --stage stage9b_omni_jump_smash` | 前移 `+0.48 m` → 左移 `+0.30 m` → 弧线对准 `+15°` → 门控落脚 → Stage 6B 极限高跳扣杀（12.0 s） | **48/48 全通关**；离地 `36–40 cm`（实机预期 `~43 cm`），PiPER `≤ 0.82x` |
| **测试工程 5 · 新版高跳扣球 (10A)** | `./run_stage10_adv_jump_smash.sh` | **Step 22b 首测推荐**：三档高点专家 RL 轨迹 + 实时 69%-SoC BMS 护栏 + `settle_kd=1.45` + 真 0g 最高点扣杀（4.8 s） | **36/36 全通关**；离地 `38–41 cm`，拍心 **`1.68–1.71 m`**，PiPER `≤ 0.70x`，BMS `0 ms >230 Nm` |
| **测试工程 5 · 后撤斜跳扣球 (10C)** | `./run_stage10_adv_jump_smash.sh --stage stage10c_oblique_back_highz` | Step 22b 高球后撤斜跳（着地前扫大腿 + 前小腿推离，远离球网 `-10 cm`）+ 高点扣杀（5.0 s） | **36/36 全通关**；着陆倾角 `1.2°–4.6°`，终倾 `≤ 0.6°`，PiPER `≤ 0.73x` |
| **测试工程 5 · 左偏斜跳扣球 (10B)** | `./run_stage10_adv_jump_smash.sh --stage stage10b_oblique_left_smash` | Step 22b 定向左偏斜跳（四髋着地剪切 + 对侧小腿抗滚转，净左移 `+8.7 cm`）+ 空中 `J1=+31°` 偏航扣杀（5.0 s） | **36/36 全通关**；拍心 **`1.70–1.72 m`**，着陆倾角 `≤ 6.0°`，终倾 `≤ 0.5°`，PiPER `≤ 0.69x` |
| **测试工程 7 · 站立体检 (11-0)** | `./run_stage11_normal_hit.sh` | **普通击球首测必跑**：21.485 kg 标定零漂移静站（`Kp=38, Kd=1.45, tau_ff=0`）+ 腕部 `±6°` 0xAD 通信体检（4.0 s） | **8/8 PASS**；倾角 `≤ 2.2°`，里程计漂移 `≤ 1.0 cm`，`sum12 = 54–55 Nm` |
| **测试工程 7 · 中位正手 (11A)** | `./run_stage11_normal_hit.sh --stage stage11a_mid_center_clear` | 中位正手高远回中（`z=1.08 m → deep_center`，4.2 s，冻结 `champion_physx_v2` 纯 NumPy 100 Hz） | **动捕 4/4 & 纯机载无动捕 4/4 合法回球**；误差 `2.9–7.5 cm`，PiPER `≤ 0.65x` |
| **测试工程 7 · 低球挑高 (11B)** | `./run_stage11_normal_hit.sh --stage stage11b_low_lift` | 低球屈膝挑后场（`z=0.82 m → deep_center`，4.2 s） | **8/8 零摔倒/零触地**；标称 4/4 落区命中，压测 3/4 合法回球 |
| **测试工程 7 · 高球高击 (11C)** | `./run_stage11_normal_hit.sh --stage stage11c_high_clear` | 高球重叠带原地伸腿仰拍高击（`z=1.40 m → deep_center`，不跳跃，4.2 s） | **动捕 4/4 & 纯机载无动捕 4/4 合法回球**；误差 `3.7–8.0 cm`，BMS `≤ 124 Nm` |
| **测试工程 7 · 左移斜线 (11D)** | `./run_stage11_normal_hit.sh --stage stage11d_forehand_left_crosscourt` | 左侧移正手大斜线回左后场（`Δy=+0.42 m → deep_left`，4.5 s） | **动捕 4/4 & 纯机载无动捕 4/4 合法回球**；误差 `3.9–7.5 cm`，倾角 `≤ 16.0°` |
| **测试工程 7 · 右移反手 (11E)** | `./run_stage11_normal_hit.sh --stage stage11e_backhand_right_crosscourt` | 右侧移反手大斜线回右后场（`Δy=-0.42 m → deep_right`，4.5 s） | **8/8 零摔倒/零触地**；动捕 4/4 击中（2/4 合法），精打建议动捕 |
| **测试工程 7 · 上网放网 (11F)** | `./run_stage11_normal_hit.sh --stage stage11f_front_net_drop` | 上网前移缓冲搓放网前小球（`Δx=+0.55 m → front_drop`，4.5 s） | **动捕 4/4 击中（3/4 合法）& 纯机载无动捕 4/4 合法回球**；误差 `5.7–8.2 cm` |
| **测试工程 7 · 后撤深球 (11G)** | `./run_stage11_normal_hit.sh --stage stage11g_backcourt_retreat_clear` | 后撤步底线深球回击（`Δx=-0.38 m → deep_center`，4.5 s） | **8/8 零摔倒/零触地**；标称 4/4 合法，对 10ms 时延敏感（建议调 `lead`） |
| **测试工程 7 · 双侧跨步 (11H)** | `./run_stage11_normal_hit.sh --stage stage11h_wide_lunge_left_right` | 宽幅双侧跨步大变线救球 2 拍连击（左 `+0.65 m` 斜右 → 右 `-0.55 m` 斜左，7.0 s） | **8/8 零摔倒/零触地**；动捕 6/8 & 纯机载无动捕 6/8 合法，倾角 `≤ 15.5°` |
| **测试工程 7 · 4 拍拉锯 (11I)** | `./run_stage11_normal_hit.sh --stage stage11i_rally_4shot_medley` | 全场 4 拍连续拉锯综合检验（中位 → 网前 → 左斜 → 高球，10.8 s） | **动捕 16/16 (100%) 合法回球**（误差 `5.2 cm`）& 纯机载无动捕 **12/16 (75%)** 合法 |

### 常用可选参数
- **仅测 Go2 移动不带 PiPER（Stage 8A/8B 首测排障可选）**：
  ```bash
  ./run_stage8_small_walk.sh --no-piper
  ```
- **临时切换 Go2 网卡或 PiPER CAN 口**：
  ```bash
  GO2_IFACE=enx9c69d36ff46a PIPER_CAN=can0 ./run_stage8_small_walk.sh
  ```
- **单阶段离线 Dry-Run 复核**（支持任意阶段，绝不驱动电机）：
  ```bash
  ./run_stage8_small_walk.sh --mode dry-run --stage stage8a_walk_approach_safe
  ./run_stage8_small_walk.sh --mode dry-run --stage stage8b_walk_omni_maneuver
  ```
- **路线 B1 外部 UDP 触发 / 模拟来球流（另开终端）**：
  ```bash
  .venv/bin/python sim2real_test/send_intercept_trigger.py --mode trigger --target 0.30,0.16,1.24
  .venv/bin/python sim2real_test/send_intercept_trigger.py --mode sim-ball --target 0.30,0.14,1.26 --flight-s 1.0
  ```

---

## 3. 推荐现场测试推进顺序

1. **小范围移动专场（测试工程 3）**：
   `./run_probe.sh` → `./run_dry_run_all.sh` → `./run_stage8_small_walk.sh --stage stage8_trot_inplace`（8-0 原地对称踏步 3.8 s，先验后腿离地干脆）→ `./run_stage8_small_walk.sh`（8A 直线前移 `+0.85 m`）→ 检查 `live_logs/` 倾角与温升 → `./run_stage8_small_walk.sh --stage stage8b_walk_omni_maneuver`（8B 全向机动）。
2. **满载高跳专场（测试工程 1 → 测试工程 2）**：
   `./run_probe.sh` → `5A` → `5B` → `6A`（实机 `37.0 cm`）→ `6B`（实机 `43.6 cm`）→ 仅在电量 `95–100%` + 重型保护绳下再冲 `7A/7B`。
3. **移动 + 高跳扣杀专场（测试工程 4，建议电量 `≥ 70%`、电机 `< 50°C`）**：
   `./run_probe.sh` → `./run_dry_run_all.sh` → `./run_stage9_approach_jump.sh`（9A 直线 `+0.65 m` 逼近 + 37 cm 高跳扣杀）→ 检查 `live_logs/` 落脚倾角与滞空 → `./run_stage9_approach_jump.sh --stage stage9b_omni_jump_smash`（9B 全向走位 + 43 cm 高跳扣杀）。
4. **新版 Step 22b 进阶三档斜跳扣球专场（测试工程 5，电量 `≥ 65%` 即可安全测试，全程自带 69%-SoC 实时 BMS 护栏）**：
   `./run_probe.sh` → `./run_dry_run_all.sh` → `./run_stage10_adv_jump_smash.sh`（10A 垂直高点扣杀 + `settle_kd=1.45`）→ `./run_stage10_adv_jump_smash.sh --stage stage10c_oblique_back_highz`（10C 高球后撤斜跳 `-X`）→ `./run_stage10_adv_jump_smash.sh --stage stage10b_oblique_left_smash`（10B 定向左偏斜跳 `+Y` + 空中偏航扣杀）。
5. **普通击球全 10 类动作可行性验证专场（测试工程 7，`Stage 11_0 ~ 11I`，冻结 `champion_physx_v2` 纯 NumPy 100 Hz，默认启用 PiPER `0xAD` 高跟随与 69%-SoC BMS 护栏，全程零起跳峰值力矩仅 `≤ 137 Nm`）**：
   - 先做 10 阶段零动作离线自检：`./run_stage11_normal_hit.sh --all-dry-run`
   - 推荐上机递进顺序（`≥ 2.5 m × 2.5 m` 防滑垫 + 松弛保护绳，前留 `0.8 m` / 左右留 `0.9 m` / 后留 `1.0 m`）：
     `stage11_0_standby`（零漂移静站 + 腕部 `0xAD` 体检）→ `stage11a_mid_center_clear`（中位正手高远）→ `stage11c_high_clear`（`1.40 m` 高球伸腿高击）→ `stage11b_low_lift`（`0.82 m` 低球屈膝挑高）→ `stage11d_forehand_left_crosscourt`（左侧移正手斜线）→ `stage11f_front_net_drop`（上网搓放小球）→ `stage11e_backhand_right_crosscourt` / `stage11g_backcourt_retreat_clear`（右移反手 / 后撤深球步法验证）→ `stage11h_wide_lunge_left_right`（宽幅双侧跨步 2 拍）→ `stage11i_rally_4shot_medley`（全场 4 拍连续拉锯终极体检）。
   - 如接入外部动捕 / UDP 3D 球点实时拦截：`./run_stage11_normal_hit.sh --mode intercept --stage stage11a_mid_center_clear --target 0.30,0.20,1.10`。

---

## 4. 本地参考文档、压测报告与 Isaac Sim 效果视频

- **完整技术交接文档**：`~/quadsmash_real_test/HANDOVER.md`（含 Stage 0 ~ Stage 10C 全参数与历史日志）
- **核心代码与冻结权重**：
  - `sim2real_test/normal_hit_controller.py` + `sim2real_test/weights/eth_normal_hit_champion_physx_v2.npz`（测试工程 7：普通击球全 10 类动作纯 NumPy 控制器 + `0.00 mm` 标定 FK + RK4 虚拟发球机 + 实时 BMS 护栏）
  - `sim2real_test/advanced_jump_smash_controller.py` + `sim2real_test/weights/step22b_triband_jump_profiles.npz`（测试工程 5：Step 22b 三档高点斜跳扣杀 + 实时 BMS 护栏 + `settle_kd=1.45`）
  - `sim2real_test/approach_jump_controller.py`（测试工程 4：移动+零剪切 IK 门控落脚+防 BMS 过流高跳扣杀）
  - `sim2real_test/small_area_walk_controller.py` + `sim2real_test/weights/go2_walk_baryn_mlp.npz`（测试工程 3）
  - `sim2real_test/rl_hybrid_controller.py` + `sim2real_test/weights/v33d_rl_jump_profile.npz`（测试工程 1B & 2）
  - `sim2real_test/safe_motion_controller.py` + `sim2real_test/weights/g04_elite_metrics.json`（Stage 0–5B）
  - `sim2real_test/real_robot_test_runner.py`（100 Hz 真机调度、多通道急停与 v2 遥测落盘）
- **PhysX 双频压测报告**：`sim2real_test/reports/`
  - 测试工程 7：`test_eng7_normal_hit_REPORT.md` / `test_eng7_normal_hit_summary.json`（1000 Hz 全 10 类动作 × 4 工况 = 80 车道，100% 零摔倒/零触地/BMS 安全）
  - 测试工程 5：`test_eng5_step22b_adv_jump_REPORT.md` / `test_eng5_step22b_adv_jump_2khz_REPORT.md`
  - 测试工程 4：`test_eng4_approach_jump_REPORT.md` / `test_eng4_approach_jump_2khz_REPORT.md`
  - 测试工程 3：`test_eng3_small_walk_REPORT.md` / `test_eng3_small_walk_2khz_REPORT.md`
  - 测试工程 2：`test_eng2_unleashed_REPORT.md` / `test_eng2_unleashed_2khz_REPORT.md` / `test_eng2_unleashed_backemf_REPORT.md`
  - 测试工程 1：`high_jump_planAB_REPORT.md` / `high_jump_planAB_2khz_REPORT.md`
- **Isaac Sim 6.0.1 有头 RTX 效果视频（已同步至笔记本本地，上机前可直接预览预期动作）**：
  - 精选合集快捷目录：`sim2real_runs/showcase/`
    - `01_safe_motion_showcase.mp4`（无球安全动作流）
    - `02_test_eng2_unleashed_jump_showcase.mp4`（测试工程 2：20.71 kg 满载物理极限高跳）
    - `03_test_eng3_small_walk_showcase.mp4`（测试工程 3：20.71 kg 满载小范围移动）
    - `04_test_eng4_approach_jump_showcase.mp4`（测试工程 4：20.71 kg 满载移动+稳姿落脚+高跳扣杀）
    - `05_test_eng5_step22b_adv_jump_showcase.mp4`（测试工程 5：Step 22b 进阶三档定向斜跳扣球）
    - `06_test_eng7_normal_hit_showcase.mp4`（测试工程 7：普通击球全动作可行性合集 — 4 拍拉锯/中位/低挑/高击/左斜/放网/宽幅双侧跨步）
  - 完整分段视频与关键帧目录：
    - `sim2real_runs/20261211_test_eng7_normal_hit/video/`
    - `sim2real_runs/20261203_test_eng5_step22b_adv_jump/video/`
    - `sim2real_runs/20261201_test_eng4_approach_jump/video/`
    - `sim2real_runs/20261201_test_eng3_small_walk/video/`
    - `sim2real_runs/20261201_test_eng2_unleashed/video/`
    - `sim2real_runs/20261128_safe_motion_nofall/video/`
- **实机测试日志自动落盘目录**：`live_logs/`（每次 `--mode live` / `--mode intercept` 自动生成 `<timestamp>_<stage>.npz` 与 `_summary.json`）
