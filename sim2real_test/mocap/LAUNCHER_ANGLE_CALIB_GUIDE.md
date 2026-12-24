# FZMotion 4m 限高发球机仰角标定与实球高度测试指南

> **适用前提**：在机器狗（Go2 + PiPER）入场前，先用 FZMotion 120 Hz 动捕实测**发球机真实出球速度 $v_0$、当前仰角 $\theta_{\text{meas}}$、真实气动阻力 $k$（终端速度 $v_T$）及最高点 $z_{\max}$**。  
> **硬件约束**：场地净高 **4.0 m**（安全轨迹上限设为 **$z_{\max} \le 3.65\text{ m}$**，留 `0.35 m` 顶棚与顶角相机视场余量）；发球机**仅可调角度、初速 $v_0$ 固定**。  
> **核心程序**：[`launcher_angle_calibrator.py`](launcher_angle_calibrator.py)（纯 Python + NumPy，笔记本直接可跑）。

---

## 0. 同步代码 & 场地准备（3 分钟）

1. **在笔记本拉取最新代码**：
   ```bash
   cd ~/quadsmash_real_test
   git pull origin real-robot-test-sync
   source .venv/bin/activate
   ```
2. **清理机器狗出场地**：本步**不要把 Go2 放在场地中央**，只留发球机在预定发球位（尽量用胶带在地面标出发球机底座位置，防止后续移动）。
3. **贴反光条（3–5 颗测试羽毛球）**：
   - 在球头软木与羽毛根部交界处对称贴 3–4 小块薄 3M 反光贴（总增重 `< 0.25 g`），程序会自动将 `9.5 cm` 内的多个反光点聚类为单颗球质心，不怕 FZMotion 拆点。
   - **可选但推荐**：用卷尺量一下发球机炮口中心离地高度（例如 `1.15 m`），启动时传入 `--muzzle-height-m 1.15`，能把动捕前 `30–80 ms` 盲区精确回推到炮口真实初速 $v_0$。

---

## 1. 首轮摸底：当前角度连发 5 球，自动算出调角方案

在笔记本（或接了 FZMotion 流的终端）运行 `live-stdin`，**先静置 1–2 秒**让程序自动学习场地静态背景点，然后用发球机以当前角度间隔 2–3 秒连发 5 球：

```bash
<mocap_raw_receiver> | python3 sim2real_test/mocap/launcher_angle_calibrator.py live-stdin \
  --shots 5 \
  --ceiling-m 4.0 \
  --ceiling-margin-m 0.35 \
  --target-hit-z 1.24 \
  --min-flight-time 0.78 \
  --save-jsonl sim2real_test/live_logs/launcher_calib/round1_raw.jsonl \
  --out-json sim2real_test/live_logs/launcher_calib/round1_report.json
```

> **常用可选参数**（按现场情况追加即可）：
> - 量出了炮口离地高（如 `1.15 m`）：加 `--muzzle-height-m 1.15`
> - 场地中间架了羽毛球网（如距发球机 `3.2 m`、网高 `1.55 m`）：加 `--net-dist-m 3.2 --net-height-m 1.55`
> - 想先测**站立普通击球**（Stage 11，目标高 `1.05 m`，仅需 `0.55 s` 飞行时间）：把 `--target-hit-z 1.24 --min-flight-time 0.78` 改为 `--target-hit-z 1.05 --min-flight-time 0.55`（注：默认跳扣报告里也会同时附带站立击球的对照建议！）

**实时输出说明**：
- 每打完 1 球，终端立刻打印一行：实测仰角、初速 $v_0$、预测最高点 $z_{\max}$（若撞到 4m 顶棚会自动标 `[CEILING_HIT]` 并仅用撞顶前上升段拟合，不会算废！）、下落到 `1.24 m` 的飞行时间 $T_{\text{hit}}$ 与水平距离 $x_{\text{hit}}$。
- 采满 5 球（或按 `Ctrl+C` 提前结束）后，程序自动打印完整报告，重点看 4 项：
  1. **核心调角指令**（例如：`将发球机仰角【调低 -6.5°】（47.0° -> 40.5°）`）；
  2. **可行仰角窗口**（例如 `[34.5°, 42.0°]`，均保证 $z_{\max} \le 3.65\text{ m}$ 且 $T_{\text{hit}} \ge 0.78\text{ s}$）；
  3. **固定初速仰角速查表**（`15°–65°` 每 `2.5°` 一行，直观看到不同角度的最高点、飞行时间、落距和 Go2 站距）；
  4. **Go2 推荐站距与世界系坐标**：`D_robot = x_hit + 0.30 m`（因为 Go2 跳扣甜区位于机身正前方 `+0.30 m` 处）。

---

## 2. 按建议调整发球机仰角，复测 3–5 球验收

1. 按照第 1 步给出的 `Δθ` 调节发球机仰角旋钮/刻度（如果有手机水平仪 App 贴在发球机导轨上量相对角度变化最准）。
2. 再次采集 3–5 球复验：
   ```bash
   <mocap_raw_receiver> | python3 sim2real_test/mocap/launcher_angle_calibrator.py live-stdin \
     --shots 5 \
     --ceiling-m 4.0 \
     --ceiling-margin-m 0.35 \
     --target-hit-z 1.24 \
     --min-flight-time 0.78 \
     --save-jsonl sim2real_test/live_logs/launcher_calib/round2_verify_raw.jsonl \
     --out-json sim2real_test/live_logs/launcher_calib/round2_verify_report.json
   ```
3. **调角验收硬标准（全部满足即可进狗测试）**：
   - **安全不碰顶**：`ceiling_hits_count == 0` 且中位 `pred_z_max_m <= 3.65 m`（留足相机视野与 4.0 m 顶棚余量）；
   - **起跳时间充足**：
     - 跳扣（Stage 4 / 10A）：`T_hit >= 0.78 s`（`0.55 s` 起跳提前量 + `42 ms` 动捕延迟 + `0.15 s` 轨迹锁定）；
     - 若初速受限导致 4m 内 $T_{\text{hit}} \in [0.55, 0.75]\text{ s}$，可先跑**站立击球 Stage 11**，或给发球机底座垫高 `0.25–0.40 m` 再测；
   - **发球重复性**：`current_hit_spread_xy_mm <= 150 mm`（落点散布过大说明发球机机座晃动或球羽损坏）；
   - **记下实测终端速度**：报告最底行给出的 `--drag-vterm X.XX`（后续直接填给 `real_robot_test_runner.py` 替代默认 `6.80 m/s`，让落点预测与真实球完全对齐！）。

---

## 3. 离线复算与快速查表命令

- **离线重分析已录好的 `.jsonl`**（例如改用不同目标击球高度 `1.10 m` 或加网高约束重算，无需重新发球）：
  ```bash
  python3 sim2real_test/mocap/launcher_angle_calibrator.py analyze-jsonl \
    --inputs sim2real_test/live_logs/launcher_calib/round1_raw.jsonl \
    --ceiling-m 4.0 --target-hit-z 1.24 \
    --out-json sim2real_test/live_logs/launcher_calib/round1_recalc.json
  ```
- **纯物理速查表**（已知大致初速，如 `v0=16 m/s, z0=1.15 m`，快速看哪个角度不碰顶）：
  ```bash
  python3 sim2real_test/mocap/launcher_angle_calibrator.py angle-table \
    --v0 16.0 --z0 1.15 --ceiling-m 4.0 --target-hit-z 1.24 --current-pitch 48.0
  ```

---

## 4. 地面贴标 & 同步数据回传

1. 按验收报告的 `Go2 推荐站距`（`x_hit + 0.30 m`）和 `go2_stand_xy_w`，在场地地板上用十字胶带标出 **Go2 起跳站位点** 和 **球落甜区投影点**。
2. 如需工作站这边一起帮看实测结果和二次微调，在笔记本把报告推回 GitHub（或直接把终端打印粘贴发回）：
   ```bash
   cd ~/quadsmash_real_test
   git add sim2real_test/live_logs/launcher_calib/*_report.json
   git commit -m "data(mocap): add launcher angle calibration reports"
   git push origin real-robot-test-sync
   ```
