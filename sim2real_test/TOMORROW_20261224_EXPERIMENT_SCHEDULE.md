# 2026-12-24 动捕场地真机扣球完整动作体检实验日程

> **当前代码基线**：`origin/real-robot-test-sync`（包含 P0 三路 FK 统一、42 ms 动捕延迟修复、场地坐标变换、16 姿态 LOO 门控与 100 Hz 动捕逐帧同步录包）。  
> **当日定位**：带反光贴的动捕羽毛球尚未到货，今天专注做 **「零实球风险下的完整扣球动作 120 Hz 动捕全身深度体检」**，把精标定泛化、高速挥拍动态误差、完整跳扣全流程和普通击球全身联动全部查透。  
> **配套 3D 贴球图**：[`mocap/go2_piper_mocap_3d.html`](mocap/go2_piper_mocap_3d.html) · [`mocap/go2_piper_mocap_3d_blueprint.png`](mocap/go2_piper_mocap_3d_blueprint.png)

---

## 0. 开机前 5 分钟硬检查（Pre-Flight Safety Gate）

1. **确认虚拟环境与代码版本**：
   ```bash
   cd ~/quadsmash_real_test
   source .venv/bin/activate
   git log -n 2 --oneline
   ```
2. **机械与电气安全红线**：
   - 顶部安全保护绳已挂妥且留足松弛度（起跳/挥拍均不勾臂）；
   - **拍头 12 点 `R_top` 反光球**务必用薄黑电工胶带/细扎带防甩锁固（高速扣球 `>100 g` 离心力）；
   - **12-23 过温铁律**：标定或等待间隔超过 1 分钟时，Go2 按完 `L2+A` 趴下后**必须立刻按 `L2+B` 切阻尼松弛态**，严防尾部重负载下后髋持续堵转触发 `78°C` 过温保护；
   - Go2 电量 `SoC > 60%`，电机初始峰温 `< 40°C`；断电前务必先托住 PiPER 球拍再关电源。
3. **启动 FZMotion 120 Hz 实时桥接**（确保稳定 `~120 Hz`、零丢包、真实延迟显示 `~42 ms`）：
   ```bash
   <mocap_raw_receiver> | python3 sim2real_test/fzmotion_wholebody_calibrator.py track-stdin \
     --frame-mode launch_origin \
     --udp-out 127.0.0.1:15555 \
     --mocap-udp-out 127.0.0.1:15556
   ```
   *(注：如动捕接收端跑在另一台动捕主机上，把 `127.0.0.1` 替换为本机 IP `172.21.228.205`。)*

---

## 实验 1（30–40 min，零动态风险）：12–16 姿态多轴精标定 + LOO 门控通关

- **目标**：消除 3 姿态留一验证 `17.55 mm` 过拟合，获得全工作空间泛化的 `fzmotion_joint_calib_v2.json`。
- **步骤**：
  1. 打印 16 组安全无碰多轴标定姿态清单（覆盖 `J1/J2/J3/J4/J5/J6`）：
     ```bash
     python3 sim2real_test/fzmotion_wholebody_calibrator.py pose-plan
     ```
  2. 依次采集 12–16 组只读同步快照（站姿 12–14 组 + 趴姿 2 组交叉验证，每组 `pair-snapshot --label P01_...`）。
  3. 立即联合求解并自动执行留一姿态交叉验证（LOO CV）：
     ```bash
     python3 sim2real_test/fzmotion_wholebody_calibrator.py solve-joint-calib \
       --snapshots sim2real_test/live_logs/fzmotion_calib/20261224_*.json \
       --out-json sim2real_test/weights/fzmotion_joint_calib_v2.json
     ```
- **硬验收标准**：输出 JSON 中 **`loo_gate_passed == true`**（最坏留一甜区误差 **`≤ 5.0 mm`**、拍面法向 **`≤ 1.0°`**）。

---

## 实验 2（30 min，不跳只挥拍）：静站高速挥拍逐帧同步审计

- **目标**：零摔倒风险下，首次通过 `120 Hz` 动捕真值 vs `100 Hz` 机载 FK 逐帧对齐，查清高速扣球挥拍本身是否有问题。
- **操作**（先跑 2 次常规 `0x00`，再跑 2–3 次 `--piper-high-follow` `0xAD`）：
  ```bash
  # 2A: 常规 0x00 挥拍基准
  python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage1_arm_only \
    --go2-iface enx9c69d36ff46a --piper-can can0 \
    --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v2.json \
    --mocap-port 15556 --release-high-level --i-understand-hardware-risk

  # 2B: 0xAD 高随动全速扣杀挥拍
  python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage1_arm_only \
    --go2-iface enx9c69d36ff46a --piper-can can0 \
    --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v2.json \
    --mocap-port 15556 --piper-high-follow --release-high-level --i-understand-hardware-risk
  ```
- **重点排查 4 项**：
  1. 高速过最高点瞬间 `||p_sweet_mocap(t) - p_sweet_fk(t)||`（直接量出碳杆弹性甩鞭形变 + 夹具扭转）；
  2. 真实甜区线速度与过峰瞬间拍面法向（确认下压扣球而非平推/掀拍）；
  3. 端到端指令到起动/过峰真实时延（复核 `0xAD ~110 ms` vs `0x00 ~210 ms`）；
  4. 高速挥拍时 15 颗反光球（尤其拍头 12 点）有无掉球或遮挡丢帧。

---

## 实验 3（45–60 min，明日核心）：悬吊靶球 + 虚拟球流 完整原地跳扣体检

> **现场建议**：用细棉线从上方支架**悬吊一颗普通废羽毛球**在目标点（如 `(0.30, 0.00, 1.24) m`），配合手机 240 fps 慢动作侧面录像。无需动捕追踪此球，即可肉眼 + 120 Hz 动捕双重验真「起跳→最高点→甜区抽击→稳站落地」。

### 3A｜干跳录包摸底（3 次，先不挂球）
```bash
python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage10a_adv_highz_smash \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v2.json \
  --mocap-port 15556 --release-high-level --i-understand-hardware-risk
```
- 可追加 1 次 `--track track_b_calib --piper-high-follow --piper-lead-s 0.11` 对比全速扣杀。
- 重点核对：动捕实测**真实腾空高度**、起跳后移 `ΔX`（对比规划器假设 `-0.29 m`）、机身最高点时刻 vs 甜区过峰时刻是否对齐。

### 3B｜悬吊球实抽 + 虚拟来球全链路联调（5 次，Stage A0 门控）
- 把悬吊球挂到 3A 实测甜区最高点，控制机进入拦截模式：
  ```bash
  python3 sim2real_test/real_robot_test_runner.py --mode intercept --stage stage4_triggered_intercept \
    --go2-iface enx9c69d36ff46a --piper-can can0 \
    --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v2.json \
    --mocap-port 15556 --max-ball-age-ms 90 --max-shots 5 \
    --release-high-level --i-understand-hardware-risk
  ```
- 另一终端先发 3 次固定触发、再发 2 次虚拟气动来球流（提前跑通 `UDP -> 42 ms 延迟补偿 -> RK4 预测 -> 倒计时起跳扣杀` 全链路）：
  ```bash
  # 固定触发（3 次）
  python3 sim2real_test/send_intercept_trigger.py --host 127.0.0.1 --port 15555 --mode trigger --lead-s 0.80 --target 0.30,0.0,1.24

  # 虚拟气动来球流（2 次）
  python3 sim2real_test/send_intercept_trigger.py --host 127.0.0.1 --port 15555 --mode sim-ball --target 0.30,0.0,1.24 --flight-s 0.95
  ```
- **Stage A0 硬验收标准**：
  - 5/5 零摔倒、`max_tilt ≤ 20°`、`BMS >230 Nm ≤ 30 ms`、电机峰温 `< 45°C`；
  - 动捕实测甜区命中靶点 **`≤ 15 mm`**、时机误差 **`≤ 8 ms`**、重复性标准差 `< 10 mm`；
  - 慢动作肉眼确认：甜区正抽球头、拍面明确下压、无打框/擦绳/收拍扫腿。

---

## 实验 4（30–45 min，电量 > 55% 且温度 < 40°C 再做）：完整动作家族体检

1. **4A｜`Stage 11A` 普通击球首次接真实 PiPER 全身联动（2 次）**：
   ```bash
   python3 sim2real_test/real_robot_test_runner.py --mode live --stage stage11a_mid_center_clear \
     --go2-iface enx9c69d36ff46a --piper-can can0 \
     --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v2.json \
     --mocap-port 15556 --release-high-level --i-understand-hardware-risk
   ```
2. **4B｜斜向跳扣 `Stage 10B`（左跳扣杀）& `Stage 10C`（后撤跳扣）各 1–2 次**：
   - 替换 `--stage stage10b_oblique_left_smash` / `--stage stage10c_oblique_back_highz`，核查斜跳位移、空中 `J1=+30°` 挥拍 Roll 扰动与脚踝球稳固性。
3. **4C｜（可选）`Stage 9A` 直线走位+定步起跳扣杀（1 次）**：
   - 替换 `--stage stage9a_walk_jump_safe`，核查走位刹车后起跳瞬间甜区 3D 重复精度。

---

## 实验 5（收尾 15 min）：归档推送回工作站分析

1. 确认 Go2 坐下并断电、托住 PiPER 球拍再关电源、接上充电器。
2. 提交并推送今日全部标定权重与逐帧同步遥测：
   ```bash
   cd ~/quadsmash_real_test
   git status -sb
   git add sim2real_test/weights/fzmotion_joint_calib_v2.json sim2real_test/live_logs/20261224_* sim2real_test/live_logs/fzmotion_calib/20261224_*
   git commit -m "data(sim2real): 2026-12-24 16-pose LOO calib & 120Hz mocap dynamic smash audit"
   git push origin real-robot-test-sync
   ```
3. 工作站拉取后立即自动输出 5 维动态体检报告：**时机差 / 空间偏置 / 碳杆甩鞭 / 挥拍反作用力姿态耦合 / 动捕遮挡盲区**。
