# 2026-12-25 新反光球 + 球网 + 手动/发球机 + Go2 真机实球扣杀测试指南

> **代码基线**：`origin/real-robot-test-sync`（包含：① 零相位二次求导防 `+53 ms` 盲区延迟起跳修复；② 实时来球标定 FK 修复；③ 球网反光球标定与防晃屏蔽 `calibrate-net` / `--net-mask-json`；④ 手动发球防手晃误触 `--min-ball-speed-mps` 与实时发球教练 `manual-coach`；⑤ 新球动捕覆盖率/最大丢帧/前 `0.18 s` 早锁体检）。

---

## 0. 同步代码 & 球网反光球贴法红线（3 分钟）

1. **笔记本拉取最新代码**：
   ```bash
   cd ~/quadsmash_real_test
   git pull origin real-robot-test-sync
   source .venv/bin/activate
   ```
2. **球网反光球贴法（极重要，防与狗/机械臂 15 球拓扑冲突！）**：
   - 在球网顶绳上贴 **3 颗**（左端网柱顶、网中央、右端网柱顶）或 **5 颗**反光球；
   - **硬约束**：球网上任意两颗反光球的间距**必须 `≥ 0.40 m`**（推荐 `≥ 1.0 m`），这样永远不会与 PiPER 关节对（`8–11 cm`）或拍头三角（`19–22 cm`）发生拓扑误识别！
3. **Go2 地面站位十字标微调建议**：
   - 昨天 Round 2 三球落点 `X_w` 为 `-1.55 / -1.99 / -1.71 m`，建议 Go2 脚下站位从 `(-2.06, +0.13) m` 往后微退 6 cm 到 **`XY = (-2.12, +0.13) m`**（距发球机口约 `6.1 m`，朝向 `+X` / `Yaw ≈ +3°`），可把偏深的 #2 球也稳稳收入拦截盒 `x ∈ [0.12, 0.54] m` 内。

---

## 阶段 1（3 分钟，无狗无飞球）：标定球网并生成防晃动掩码

把球网架好、球网反光球贴好后，**场地内不要放狗、不要抛球**，静置采集 2.5 秒：

```bash
<mocap_raw_receiver> | python3 sim2real_test/mocap/launcher_angle_calibrator.py calibrate-net \
  --seconds 2.5 \
  --z-min 1.05 --z-max 1.90 \
  --mask-radius-m 0.16 \
  --out-json sim2real_test/weights/net_mask_v1.json
```

- **验收检查**：终端打印 `robot_topology_safe` 为 **安全**（最小间距 `≥ 0.35 m`），`net_height_m` 约 `1.52–1.58 m`。
- 后续所有命令传入 `--net-mask-json sim2real_test/weights/net_mask_v1.json`，即可：
  1. **防误触**：对网球（`0.16 m` 球体）和网顶绳（`0.12 m` 柱体）全程免疫微晃，绝不触发假来球；
  2. **自动测过网余量**：每颗球自动算出真实 3D 过网高 `z_at_net_m` 和 `net_clearance_m`。

---

## 阶段 2（10–15 分钟，无狗）：新反光球动捕体检 + 手动发球手感标定

### 2A｜新球（球头全包裹反光）发球机 5 球体检（对比昨日 `v_term=7.75`, 盲区 `350–650 ms`）
```bash
<mocap_raw_receiver> | python3 sim2real_test/mocap/launcher_angle_calibrator.py live-stdin \
  --shots 5 \
  --ceiling-m 4.0 --target-hit-z 1.24 --min-flight-time 0.78 \
  --net-mask-json sim2real_test/weights/net_mask_v1.json \
  --save-jsonl sim2real_test/live_logs/launcher_calib/20261225_wrapped_launcher_raw.jsonl \
  --out-json sim2real_test/live_logs/launcher_calib/20261225_wrapped_launcher_report.json
```
- **重点看 4 项**：
  1. `obs_z_max_m` & `max_dropout_ms`：新包裹球在 `2.0–2.5 m` 处丢帧是否明显减少？
  2. `track_coverage_pct`：追踪覆盖率是否稳定 `> 85%`？
  3. `v_terminal_mps`：新球增重后真实终端速度变为多少？（记下来替换 `--drag-vterm`！）
  4. `net_clearance_m`：当前 `34.2°` 能否干净过网（`> +0.15 m`）？

### 2B｜手动发球怎么发最合适？+ 实时教练 `manual-coach` 练 10 球

> **手动发球黄金动作要领（最适合 Go2 首次实球扣杀！）**：
> 1. **站位**：发球手站在球网对面，距 Go2 十字标约 **`4.0–5.0 m`**（网在中间距 Go2 约 `2.0–2.5 m`），正对 Go2 十字标；
> 2. **发球方式**：推荐 **下手高挑 / 温柔单手上抛**（类似给新手喂高球，不要平抽快球！）；
> 3. **黄金弧高（两档可选）**：
>    - **首选「零盲区黄金弧」**：最高点控制在 **`z_max ≈ 2.15–2.25 m`**（刚好压在相机视场上界内、**几乎 0 丢帧**！过网高约 `1.85–2.10 m`，从脱手到 Go2 `1.24 m` 击球点飞行 **`0.88–0.98 s`**，落速仅 `~5.0 m/s`，最好打！）；
>    - **备选「中弧高球」**：最高点 **`2.50–2.90 m`**（飞行 **`1.05–1.25 s`**，给 Go2 更多反应时间；虽在顶点短暂出视场，但前 `0.18 s` 上升段已被我们的零相位二次求导锁准！）；
> 4. **出手干脆**：准备时拿球尽量保持在胸腹下方静止或缓动，出手时干脆利落（脱手速度 `≥ 8 m/s`），配合 `track-stdin --min-ball-speed-mps 2.2` 可彻底杜绝手晃误触！

启动实时发球教练，每扔 1 球立刻在终端看 **狗前坐标 `(x, y)` 和调整方向**：
```bash
<mocap_raw_receiver> | python3 sim2real_test/mocap/launcher_angle_calibrator.py manual-coach \
  --shots 10 \
  --go2-x -2.12 --go2-y 0.13 --go2-yaw-deg 3.0 \
  --fov-z-max 2.25 --target-hit-z 1.24 --min-flight-time 0.78 \
  --net-mask-json sim2real_test/weights/net_mask_v1.json \
  --save-jsonl sim2real_test/live_logs/launcher_calib/20261225_manual_coach_raw.jsonl \
  --out-json sim2real_test/live_logs/launcher_calib/20261225_manual_coach_report.json
```
- **过关标准**：连续打出 **`≥ 4/5`** 球显示 **`★完美跳扣球`** 或 **`★可跳扣球`**（落点在狗前 `x ∈ [0.12, 0.54] m, y ∈ [-0.24, +0.24] m`，过网 `> +0.10 m`，`T ≥ 0.78 s`）即可进狗！

---

## 阶段 3（15 分钟，Go2 进场动态体检 — 暂不来真球）

1. **安全准备**：Go2 站定地面十字标 `(-2.12, +0.13) m`、朝向球网/发球机（`Yaw ≈ +3°`），顶部挂松弛保护绳，检查电量 `> 60%`、电机温度 `< 40°C`；**等间隙按完 `L2+A` 立刻 `L2+B` 切阻尼防后髋过温！**
2. **终端 1：启动 FZMotion 120 Hz 实时桥接**（加载球网防晃掩码 + `2.2 m/s` 手晃防误触门限）：
   ```bash
   <mocap_raw_receiver> | python3 sim2real_test/fzmotion_wholebody_calibrator.py track-stdin \
     --frame-mode launch_origin \
     --net-mask-json sim2real_test/weights/net_mask_v1.json \
     --min-ball-speed-mps 2.2 \
     --udp-out 127.0.0.1:15555 \
     --mocap-udp-out 127.0.0.1:15556
   ```
   - **确认终端 1 打印正常**：`Go2=(+0.000,+0.000,+0.30x)m yaw=+0.0deg`、`lat=42.x ms`、且无飞球时 **`ball=None`**（即使轻晃球网、或在网对面手里慢晃羽毛球，`ball` 仍保持 `None`！）。
3. **终端 2：先静站挥拍 1 次 + 原地干跳扣 2 次（验狗动态 & 甜区真值）**：
   ```bash
   # 3A: 静站挥拍（验证高随动 0xAD 挥拍轨迹 + 120 Hz 动捕无掉点）
   python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage1_arm_only \
     --go2-iface enx9c69d36ff46a --piper-can can0 \
     --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
     --mocap-port 15556 --piper-high-follow --release-high-level --i-understand-hardware-risk

   # 3B: 原地跳扣干跳 2 次（验证真实腾空高度、起跳后移 ΔX 与甜区过峰时刻）
   python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage10a_adv_highz_smash \
     --go2-iface enx9c69d36ff46a --piper-can can0 \
     --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
     --mocap-port 15556 --release-high-level --i-understand-hardware-risk
   ```

---

## 阶段 4（30 分钟，终极目标）：真机实球跳扣闭环！

> **务必把下方 `--drag-vterm 7.75` 替换为阶段 2 实测的新包裹球 `v_terminal_mps`！**

保持 **终端 1 (`track-stdin --net-mask-json ... --min-ball-speed-mps 2.2`)** 运行，在 **终端 2** 启动实球拦截模式：

```bash
python3 sim2real_test/real_robot_test_runner.py --mode intercept --stage stage4_triggered_intercept \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
  --drag-vterm 7.75 \
  --lead-time-s 0.52 \
  --max-ball-age-ms 90 \
  --mocap-port 15556 \
  --max-shots 5 \
  --release-high-level --i-understand-hardware-risk
```

*(如先用常规 `0x00` 挥拍稳定打中后想提升出拍爆发力，可再追加 `--piper-high-follow --piper-lead-s 0.11` 试全速扣杀！)*

### 推荐测试顺序（先易后难，最快打成首记真机扣球！）
1. **4A｜手动发球 5 球（最稳首杀）**：用阶段 2B 练熟的 `2.15–2.25 m` 零盲区温柔抛球，每球间隔 5 秒（等 Go2 稳站回正、日志显示重新进入 `ARMED_WAIT` 再发下一球），旁侧手机开 `240 fps` 慢动作录像！
2. **4B｜现场 3 条快速微调法则（看慢动作 + 终端误差，1 球立竿见影）**：
   - **挥拍偏早**（球还在拍上方没落下来就挥空）→ 减小 `--lead-time-s`（如 `0.52 -> 0.48`，每 `0.02 s` 对应约 `10 cm` 球高）；
   - **挥拍偏晚**（球已落到拍面下方才挥过去）→ 增大 `--lead-time-s`（如 `0.52 -> 0.56`）；
   - **前后/左右偏**：若连续 2 球稳定偏拍头外侧或偏机身内侧 `5–10 cm`，直接把 Go2 站位沿地板胶带微调 `5–10 cm` 即可。
3. **4C｜发球机 `34.2°` 全自动实球跳扣 5 球**：手动发球稳定命中后，切回已定型的发球机自动连发 5 球验收！

---

## 阶段 5：同步日志回传工作站

测试结束后（**先托住 PiPER 球拍再关电源！**），将今日标定与实球日志推回 GitHub，我这边立刻帮你逐帧分析甜区命中精度与时间偏差：
```bash
cd ~/quadsmash_real_test
git add sim2real_test/weights/net_mask_v1.json sim2real_test/live_logs/launcher_calib/20261225_*_report.json
git commit -m "data(sim2real): 2026-12-25 wrapped ball, net calib & live smash logs"
git push origin real-robot-test-sync
```
