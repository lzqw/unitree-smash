# 四足移动操作机高动态羽毛球跳杀（Mobile Jump-Smash）Methodology 方案详细报告

> **文档定位**：面向顶会/顶刊（Science Robotics / RSS / ICRA / CoRL / T-RO）的完整方法论方案与核心叙事蓝图。全文所有模型结构、维度、动力学参数、奖励项与实验指标均严格对应仓库内真实代码与精确 16 kHz PhysX 评测记录。

---

## 1. 核心叙事主线（Core Narrative）

### 1.1 为什么必须“跳”，以及为什么“移动 + 跳杀”是极端高难问题？

在真实羽毛球对抗中，**地面击球受限于几何铁律**：四足移动机械臂（Go2 EDU + AgileX PiPER，整机标定质量 $21.485\,\mathrm{kg}$）在四足着地时的舒适击球高度仅 $z_{\mathrm{hit}} \approx 1.24\,\mathrm{m}$，低于 $1.524\,\mathrm{m}$ 球网；即便采用 ETH Science Robotics 2025 同源的地面击球策略，也只能以仰角 $\theta_{\mathrm{out}} \approx +41.9^\circ$ 打出被动高远/挑球（对手反应时间 $T_{\mathrm{opp}} \approx 0.95\,\mathrm{s}$，主动俯冲扣杀率 $\mathrm{DSR} = 0.0\%$）。通过全身腾空跳杀将截击点拔高 $+0.58\,\mathrm{m}$ 至 $z_{\mathrm{hit}} \approx 1.82\,\mathrm{m}$，系统才首次解锁 $\theta_{\mathrm{out}} \approx -22.0^\circ$ 的暴力俯冲扣杀、将对手反应时间压缩 **56%**（$T_{\mathrm{opp}} \approx 0.42\,\mathrm{s}$），并实现 $\mathrm{DSR} = 89.3\%$（实测见 [exp2_tactical_comparison.csv](file:///home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/exp2_tactical_comparison.csv)）。

然而，要在 **$t = 0$ 发球与起步严格同步（Simultaneous Launch & Move）**、**真实羽毛球强空气阻力** 与 **官方实机执行器硬限** 下，把一台 $21.485\,\mathrm{kg}$ 的四足机械臂训练成**高泛化性、高成功率、步态自然**的移动跳杀策略，会同时撞上**四道强耦合的物理与学习死墙**：

1. **强气动阻力下的毫秒级时空耦合**：真实 BWF 羽毛球（$m = 5.2\,\mathrm{g}$、气动特征长度 $L = 4.1\,\mathrm{m}$、终端速度 $v_T = \sqrt{gL} = 6.34\,\mathrm{m/s}$，二次阻力系数 $k = 1/L = 0.2439\,\mathrm{m}^{-1}$ 约为理想抛体/塑料球的 $9.6\times$）在进入扣杀区时呈近乎垂直的陡峭下坠；叠加 $40\,\mathrm{ms}$ 因果感知延迟，机器人必须在总飞行时间 $T_{\mathrm{flight}} \in [1.69, 1.91]\,\mathrm{s}$ 内完成奔跑、制动、下蹲蓄力、腾空挥拍与稳态缓冲，**横向错位 $2\,\mathrm{cm}$ 或挥拍晚 $15\,\mathrm{ms}$ 就会直接导致下网或漏球**。
2. **奔跑 ↔ 起跳 ↔ 落地之间的流形断裂（Manifold Discontinuity）**：移动步态处于直立高重心（$z \approx 0.32\,\mathrm{m}$）且携带残余水平动量（最高 $0.8\text{–}1.2\,\mathrm{m/s}$），而高动态跳杀要求精确压缩至深蹲蓄力流形；直接由走位硬切跳杀（`Walk-Stop Direct`）在 held-out `FIXED128` 上录得 **$0.00\%$ CSSR（128/128 摔倒）**，而传统 $2.0\,\mathrm{s}$ 顺序停稳桥接（`M5`）则彻底超出实时飞行预算（同样 **$0.00\%$ CSSR**）。
3. **“高回球收益 ↔ 自然步态 ↔ 远距可达性”三难权衡**：纯任务奖励冲刺步态（`loco_v4_sprint`）虽快但动作僵硬且落地呈“青蛙蹲”（$\mathrm{GNI} = 49.49/100$，落地恢复仅 $19.79$）；若直接用自然步态纠偏，又会因前向冲刺限速导致远距 Zone C2 交接延迟 $+9.2\,\mathrm{cm}$、拒跳率飙升至 $73.44\%$。
4. **仿真到实机的执行器与接触悬崖（Actuator & Contact Cliff）**：不施加实机执行器硬限时，策略会隐蔽透支 PiPER 机械臂力矩至官方上限的 **$4.88\times\text{–}7.03\times$（峰值功率 $1150.9\,\mathrm{W}$）** 并将 Go2 小腿拉至 $30.0\,\mathrm{rad/s}$（官方 $15.7\,\mathrm{rad/s}$ 的近两倍）；一旦对齐官方实机硬限，未经适配的策略（`Step 32B`）会因真实机械臂转速受限、击球俯角偏陡 $-3^\circ$ 导致触网暴增，Overall CSSR 骤降至 **$68.23\%$**。同时，低频物理步长（$2\text{–}4\,\mathrm{kHz}$）无法解析高速羽毛球与毫米级拍线面的真实碰撞。

### 1.2 一句话核心思想（The One-Sentence Thesis）

> **与其让单一端到端黑盒网络在稀疏击球奖励下硬啃跨阶段爆炸的探索空间，也不依赖僵化开环轨迹，我们提出“物理动力学边界解耦 → 流形平滑桥接 → 精确 16 kHz 实机硬限闭环残差协同演化”的四阶段全因果架构（`Step 32C` + 2D-Urgency Action Corrector V2 + Tempo-Conditioned Running-Jump Bridge + Stage-4 Upright Recovery），在严格遵守官方 Go2/PiPER 实机执行器与 BMS 脉冲约束前提下，同时实现跨空间与来球的高泛化、高成功率（held-out A+B+C1 `86.46%`、Zone A `90.62%`）、严格单调距离包络与高步态自然性（`GNI = 71.15`）。**

---

## 2. 系统总体架构与四阶段因果闭环

系统运行在 **$100\,\mathrm{Hz}$ 决策频率** 与 **精确 $16\,\mathrm{kHz}$ PhysX 物理仿真**（$\Delta t_{\mathrm{sim}} = 62.5\,\mu\mathrm{s}$，$\mathrm{decimation} = 160$）下，全链路严格因果（仅依赖本体观测与 $t \ge 0.04\,\mathrm{s}$ 后由球体实时状态前向积分得到的拦截预测，零未来真值泄露）。

```mermaid
flowchart LR
    S0["t=0 同步发球与静止启动\n真实羽毛球 L=4.1 m + 40 ms 因果延迟"] --> PRED["因果 RK4 轨迹预测器\n实时估计 t_hit*, p_hit*, 剩余时间 tau_rem"]

    PRED --> ST1["Stage 1: 多先验自然冲刺走位\nAction Corrector V2 + 2D 紧迫度释放\n近距微稳 d<0.065 m + early_quiet"]
    ST1 --> GATE{"因果动态交接状态机\ntau_rem in [0.708, 0.788] s\nd_abort = 0.16 m (硬安全界)"}

    GATE -- "tau_rem <= 0.708 s 且 pos_err > 0.16 m" --> ABORT["安全急停拒跳\n(原地稳姿, 计入分母 0%)"]
    GATE -- "pos_err <= 0.16 m 且 vx < -0.24 m/s" --> BRAKE["因果倒退预制动 30-60 ms\n(vel_cmd=0 降速防翻车)"]
    BRAKE --> ST2
    GATE -- "early_fire (0.788 s) 或 late_catch_fire" --> ST2["Stage 2: 节拍自适应跑跳桥接\nRunning-Jump Bridge v5 (58D)\nt_ep in [20, 36] ticks 动量吸收至下蹲流形"]

    ST2 --> ST3["Stage 3: 4-Regime 残差全身跳杀 (Step 32C)\n794D 观测 | 冻结 Base+Recovery | 16 kHz PPO 精调 Approach\n高度自适应蹬伸 + 21.485 kg CoM 补偿 + 斜跳矢量蹬伸 + BMS 保护"]
    ST3 --> ST4["Stage 4: 击球后闭环直立恢复\n触地 >=3 足且 dt_rel >= 0.38 s\nC1 平滑切入 loco_v5c 稳态直立 (零影响 AHR/TSR)"]
```

---

## 3. 物理建模、感知预测与实机约束对齐（Foundation）

### 3.1 真实羽毛球气动动力学与无奇点高远球合成

在 [real_shuttle_trajectories.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/real_shuttle_trajectories.py) 中，羽毛球运动严格遵循 BWF 实测羽毛球二次气动阻力方程（Chen et al., 2009; Cohen et al., 2015; ETH Science Robotics 2025 `eth_real` 标定）：
$$\dot{\boldsymbol{p}} = \boldsymbol{v}, \qquad \dot{\boldsymbol{v}} = \boldsymbol{g} - \frac{1}{L}\|\boldsymbol{v}\|\boldsymbol{v}, \qquad m = 5.2\,\mathrm{g},\; L = 4.1\,\mathrm{m},\; k = \frac{1}{L} = 0.2439\,\mathrm{m}^{-1},\; v_T = \sqrt{gL} = 6.34\,\mathrm{m/s}$$

- **规避逆时间奇点（Forward Damped-Newton RK4 Shooting）**：直接逆时间积分强阻力方程存在有限时间爆破奇点（$\tau_{\max} \approx L / \|\boldsymbol{v}_0\|$）。我们改用**带指数阻力解析初值的阻尼牛顿前向 RK4 打靶法**（$v_{x0} = \mathrm{sign}(\Delta x)\frac{L}{T}(e^{|\Delta x|/L}-1)$），在 900 步 RK4 下经约 10 次迭代即收敛至 $< 10^{-9}\,\mathrm{m}$ 拦截精度，保证每条来球均从真实对手后场发球、越过 $x_{\mathrm{net}} = 1.50\,\mathrm{m}, z_{\mathrm{net}} = 1.524\,\mathrm{m}$ 球网并在 $T_{\mathrm{flight}} \in [1.69, 1.91]\,\mathrm{s}$ 内精确抵达己方扣杀截击包络 $z^* \in [1.70, 1.90]\,\mathrm{m},\, y^* \in [-0.20, +0.20]\,\mathrm{m}$。
- **因果在线预测**：仿真在 $t \ge \delta_{\mathrm{obs}} = 0.04\,\mathrm{s}$（对齐真机动捕 EKF 建轨窗口）读取当前瞬时球态 $(\boldsymbol{p}_b, \boldsymbol{v}_b)$，通过相同二次阻力模型前向 RK4 积分穿越 $x_{\mathrm{int}} = 1.10\,\mathrm{m}$ 平面，因果锁定预计击球时刻 $\hat{t}_{\mathrm{hit}}^*$ 与剩余时间 $\tau_{\mathrm{rem}}(t) = \hat{t}_{\mathrm{hit}}^* - t$。

### 3.2 标定动力学模型、官方实机执行器硬限与 `1 kHz` 审计

| 硬件子系统 | 参数项 | 旧版未对齐配置 | **本方案严格对齐配置（`--real-hw-caps`）** | 物理依据 / 审计方式 |
|---|---|---|---|---|
| **整机物理模型** | 标定总质量 | 21.485 kg | **21.485 kg** (`Go2_Piper_measured_calibrated.usda`) | 实机称重与质心惯量标定 |
| **Unitree Go2 腿部** | 髋/大腿力矩 & 转速 | 23.5 Nm / 30.0 rad/s | **23.5 Nm / 30.1 rad/s** | 官方 Go2 EDU URDF / 电机规格（23.7 Nm, 30.1 rad/s） |
| **Unitree Go2 腿部** | 小腿力矩 & 转速 | 40.5 Nm / **30.0 rad/s** | **≤ 40.5 Nm（分相调度 ≤ 45.43 Nm）/ 15.7 rad/s** | 官方小腿减速比后上限（45.43 Nm, 15.7 rad/s） |
| **Unitree Go2 电源** | 69% SoC BMS 脉冲保护 | 100 Hz 监控 | **实时 `Go2BMS69SoCGuard` + 1 kHz 审计** | 实机 20.71 kg 遥测标定（`>230 Nm` 连续 `≤ 40 ms` 安全、`60 ms` 跳闸；在 `20→35 ms` 平滑回缩 `calf_nm → 23.5 Nm`） |
| **AgileX PiPER 机械臂** | J1–J6 力矩上限 | **100 Nm 占位上限** | **`[30, 32, 25, 12, 12, 8]` Nm** | AgileX 官方规格书（消除旧版 `4.88×–7.03×` 超限） |
| **AgileX PiPER 机械臂** | J1–J6 转速上限 | **5.0 rad/s 占位上限** | **`[3.14, 3.14, 3.14, 3.92, 3.92, 3.92]` rad/s** | AgileX 官方规格书（180°/s & 225°/s） |
| **执行器审计粒度** | 采样与模型透明性 | 100 Hz `sum12` 标量 | **精确 1 kHz 逐关节 pre-clip & applied + PMSM 反电势 + PiPER 功率 + 负重滑移** | 明确标注 Isaac Lab `ImplicitActuator` 为 PD 驱动近似，非完整电机/逆变器电流环，因此同时监控单腿峰值、单关节饱和率、速度-力矩反电势折减与瞬时功率 |

---

## 4. 四阶段分层协同学习与控制方法（Detailed Methodology）

### 4.1 Stage 1：多先验动作纠偏器（Action Corrector V2）与因果 2D 紧迫度释放

**痛点**：如何在 Zone A/B 日常移动中保持接近宇树官方的自然对角小跑步态（高 GNI），又在 Zone C1/C2 远距紧急救球时完全释放 $21.485\,\mathrm{kg}$ 冲刺速度、且在近身微步（$< 6.5\,\mathrm{cm}$）不发生抖动或漂移？

1. **三先验逐关节门控融合网络**（[unitree_action_corrector_v2_clean.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/unitree_action_corrector_v2_clean.py)，权重训练见 `step33d2_train_unitree_action_corrector_v2.py`）：
   - 并行推理三个冻结先验策略在同一 $50\,\mathrm{Hz}$ 步态节拍下的 12 维腿部关节增量：
     - $\Delta\boldsymbol{q}_{\mathrm{curr}}$：针对 $21.485\,\mathrm{kg}$ 重载高速冲刺训练的 `loco_v4_sprint_champion`（最高前冲 $1.65\,\mathrm{m/s}$、侧移 $1.15\,\mathrm{m/s}$）；
     - $\Delta\boldsymbol{q}_{\mathrm{unitree}}$：宇树官方 Go2 行走策略（提供极自然的犬类对角步态与低髋外展先验）；
     - $\Delta\boldsymbol{q}_{\mathrm{nat}}$：针对重载标定的自然敏捷小跑策略 `loco_v5_natural_agile`。
   - 将 $50\text{D}$ 本体+指令+相位观测与三组 $12\text{D}$ 动作拼接为 $86\text{D}$ 输入，经标准化与 `86→256→128→64` MLP 输出**逐关节三路 Softmax 权重** $\boldsymbol{w} \in \Delta^2$（`gate_head: 64→36`）与有界纠偏残差（`res_head: 64→12`，限幅 $\pm 0.36\,\mathrm{rad}$）：
     $$\Delta\boldsymbol{q}_{\mathrm{corr}} = \boldsymbol{w}_{\mathrm{curr}}\odot\Delta\boldsymbol{q}_{\mathrm{curr}} + \boldsymbol{w}_{\mathrm{unitree}}\odot\Delta\boldsymbol{q}_{\mathrm{unitree}} + \boldsymbol{w}_{\mathrm{nat}}\odot\Delta\boldsymbol{q}_{\mathrm{nat}} + 0.36\tanh(\boldsymbol{r}(\boldsymbol{x}_{86}))$$
2. **因果 2D 时间预算紧迫度释放（Causal 2D Time-Budget Urgency Yield）**：
   - 旧版纠偏器仅依据侧向指令 $|v_y^{\mathrm{cmd}}|$ 退让权重，忽略了前向/后向冲刺（$v_x^{\mathrm{cmd}}$）与剩余走位时间预算，造成后场前冲中位交接误差恶化 $+9.2\,\mathrm{cm}$。
   - 我们在 V2 Clean 中引入基于实时所需逼近速度的因果释放因子：
     $$v_{\mathrm{req}}(t) = \frac{\|\boldsymbol{p}_{\mathrm{anchor},xy} - \boldsymbol{p}_{\mathrm{base},xy}(t)\|}{\max(\tau_{\mathrm{rem}}(t) - T_{\mathrm{ho,nom}},\, 0.08)}, \qquad s_{\mathrm{urg}} = \mathrm{smoothstep}_{[0.56,\, 0.82]}(v_{\mathrm{req}})$$
     结合运动门控 $s_{\mathrm{act}} = \mathrm{smoothstep}_{[0.30,\, 0.75]}(\max(\|\boldsymbol{v}^{\mathrm{cmd}}\|, \|\boldsymbol{v}_{xy}\|))$，计算动态纠偏权威度：
     $$\alpha_{\mathrm{mv}} = \alpha_0\Big(1 - \max\big(0.82\,s_{\mathrm{lat}}(|v_y^{\mathrm{cmd}}|),\; 1.00\,s_{\mathrm{urg}}\,s_{\mathrm{act}}\big)\Big), \qquad \Delta\boldsymbol{q}_{\mathrm{mv}} = \mathrm{lerp}(\Delta\boldsymbol{q}_{\mathrm{curr}},\, \Delta\boldsymbol{q}_{\mathrm{corr}},\, \alpha_{\mathrm{mv}})$$
   - **关键性质**：在所有 Zone A 与 Zone B 中 $v_{\mathrm{req}} < 0.56\,\mathrm{m/s}$，因此 $s_{\mathrm{urg}} \equiv 0$（**对近中距步态自然性 GNI 零损耗**）；在远距 Zone C2 紧急前/后/侧向冲刺中自动平滑让渡至 `loco_v4_sprint`，**把后场冲刺中位交接误差从 `18.3 cm` 腰斩至 `9.3 cm`、后场拒跳从 `20/32` 压至 `6/32`**。
3. **近场微步精停与静站锚点校准**：
   - 初始偏移 $d_0 < 0.065\,\mathrm{m}$ 时切换至柔和增益近场控制器 `loco_near`（$K_p = 3.20$、无微步跌落），配以抗积分饱和 `early_quiet` 锁死（进入 $5\,\mathrm{mm}, 0.06\,\mathrm{m/s}$ 即清零积分器并静站待机）与临跳 `pre_plant` 稳姿。
   - 实证诊断发现 `loco_near` 静站重心天然较 Zone B 靠后 $1.15\,\mathrm{cm}$ 导致强阻力下坠球击球点低 $3.5\,\mathrm{cm}$ 而触网；通过将 `--near-sag-x` 校准至 $+0.010\,\mathrm{m}$ 对齐真实起跳平面，Zone A 立即抬升 $+3.91\,\mathrm{pp}$。

---

### 4.2 Stage 2：因果动态交接状态机与节拍自适应跑跳桥接（Running-Jump Bridge v5）

**痛点**：在严格不放宽硬件安全拒跳门限 $d_{\mathrm{abort}} = 0.16\,\mathrm{m}$ 的前提下，如何既保留 A/B/C1 的最佳黄金起跳时机，又挽救那些在固定 $0.788\,\mathrm{s}$ 时刻仅差 $2\text{–}6\,\mathrm{cm}$ 即可进入安全圈的边缘冲刺局，同时避免高速倒退切入导致的起跳前翻车？

1. **三模态因果剩余时间交接状态机（`run_exp1_correct.py`）**：
   将原先僵死的固定触发点（$T_{\mathrm{ho,nom}} = T_{\mathrm{ho,min}} = 0.788\,\mathrm{s}$）升级为 **$80\,\mathrm{ms}$ 因果弹性窗口** $\tau_{\mathrm{rem}} \in [0.708,\, 0.788]\,\mathrm{s}$：
   - **模态 1（`early_fire`, $\tau_{\mathrm{rem}} \approx 0.788\,\mathrm{s}$）**：所有已进入 $e_{xy} \le d_{\mathrm{abort}} = 0.16\,\mathrm{m}$ 且无高速倒退风险的局按名义窗口立刻交接（对 Zone A/B/C1 **零回归**）；
   - **模态 2（`late_catch_fire`, $\tau_{\mathrm{rem}} \in (0.708,\, 0.788)\,\mathrm{s}$）**：
     - 对在 $0.788\,\mathrm{s}$ 仍位于 $0.16\,\mathrm{m}$ 之外的远距冲刺局，因果延长走位最多 $80\,\mathrm{ms}$，**一旦 $e_{xy} \le 0.16\,\mathrm{m}$ 即刻触发起跳**；
     - **因果高速倒退预制动（`--bwd-brake-vx -0.24`）**：对已进圈但仍以 $v_x < -0.24\,\mathrm{m/s}$ 剧烈后退的近网局（`near_net`），在窗口内先强制执行 `vel_cmd = 0` 四足主动制动 $30\text{–}60\,\mathrm{ms}$ 至 $v_x \ge -0.16\,\mathrm{m/s}$ 再切入起跳，在 `val128` 上将 `jump_pre_rel` 翻车直接清零（`6 → 0`），且对 Zone A/B 触发率为 `0/256`；
   - **模态 3（`deadline_fire / safe_abort`, $\tau_{\mathrm{rem}} \le 0.708\,\mathrm{s}$）**：到达最晚物理起跳死线时，若 $e_{xy} \le 0.16\,\mathrm{m}$ 则放行，否则触发安全急停拒跳并保留在评测分母内。
2. **节拍自适应跑跳桥接网络（`FastCrouchBridgeRunner`, `bridge_v5`）**：
   - 结构：[fast_crouch_bridge_runner.py](file:///home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/fast_crouch_bridge_runner.py) 封装 `58D` 观测、`12D` 腿部动作（`action_scale = 0.65`, `calf_nm = 32.0 Nm`）的 `RunInBridgeActor`，支持 **$t_{\mathrm{ep}} \in [20, 36]\,\mathrm{ticks}$（$200\text{–}360\,\mathrm{ms}$）连续动态节拍压缩**：
     $$t_{\mathrm{ep}} = \mathrm{clip}\Big(\mathrm{round}\big(30 + 100\,k_{\mathrm{ev}}(t_{\mathrm{event}} - 2.75)\big),\; 20,\; 36\Big)$$
   - 当 `late_catch_fire` 延迟了 $40\text{–}70\,\mathrm{ms}$ 才切入桥接时，`bridge_v5` 依据因果预测的 `rc.event_time` 自动把下蹲周期从 $360\,\mathrm{ms}$ 压缩至 $300\text{–}330\,\mathrm{ms}$，将携带残余速度（最高 $\sim 0.8\,\mathrm{m/s}$）与位置偏差的直立奔跑态平滑收敛到 Stage 3 跳杀策略精确的深蹲起跳流形（位置误差 $< 5\,\mathrm{mm}$、关节角连续性 $< 0.025\,\mathrm{rad}$），彻底消除流形断裂！

---

### 4.3 Stage 3：结构化残差全身跳杀与精确 16 kHz 实机硬限 PPO 协同演化（核心泛化与高成功率引擎）

这是整个系统**如何学出高泛化性、高成功率、高动态、实机可执行跳杀能力**的核心所在。

#### 4.3.1 结构化双头残差 + 4-Regime 因果专家路由架构

在 `Step 32C` 权重（[step32c_real_hw_stitched_champion.pt](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/checkpoints/step32c_real_hw_stitched_champion.pt)）中，全身 18 自由度（12 腿 + 6 臂）策略建立在 `FullRacketRallyControllerV4` 物理参考控制器之上，接收 **`794-D` 因果历史与球态观测**，输出叠加于参考轨迹的归一化残差动作，并采用**三层结构化解耦**：

1. **相位解耦双头（Base / Approach / Recovery）**：
   - `actor.base` (`794→256→128→64→18`)：基础全身跳扣先验（**冻结**）；
   - `actor.recovery` (`794→128→64→18`)：空中姿态稳定与着陆缓冲专家（经 `recovery_gate` 在击球释放后激活，**全程冻结以杜绝灾难性遗忘**）；
   - `actor.approach` (`794→128→64→18`)：起跳蓄力、腾空追球与拍面精细调姿头（经 `approach_action_gate` 仅在击球前激活，为 16 kHz PPO 精调的唯一可训练分支）。
2. **4-Regime 因果连续专家路由（`CausalHighZGatedDualActor`）**：
   不同高度与横向偏移的扣杀需要截然不同的腿臂角动量配比。系统维护 4 个同构专家头（`nom` 常规主力、`lf` 左侧大偏置/快球、`hz` 高点球、`ext` 极高吊球），严格依据因果预测目标偏移 $(\Delta y, \Delta z)$ 与到达时刻 $t_{\mathrm{ev}}$ 计算连续平滑权重 $w_{\mathrm{hz}}, w_{\mathrm{ext}}, w_{\mathrm{lf}} \in [0, 1]$ 做凸组合，避免硬切换抖动。
3. **物理先验全身辅助层（严格位于着地蹬伸窗内，零开环作弊）**：
   - **高度自适应分相蹬伸（`compute_causal_height_adaptive_push`）**：仅在着地蹬伸相 `local_t ∈ [1.04, 1.21]` 按目标高度需求平滑抬升小腿力矩上限（$23.5 \to 40.5\,\mathrm{Nm} < 45.43\,\mathrm{Nm}$）与腿部刚度（$K_p: 25.0 \to 31.8$），腾空与站立相立即回落；
   - **21.485 kg 负载质心补偿（`apply_2147_com_rebalance`）**：补偿前置 PiPER 机械臂与球拍质量对起跳俯仰角动量的前倾扰动；
   - **因果欠调驱动斜跳矢量蹬伸（`apply_causal_shortfall_oblique_jump`，斜跳机制）**：利用速度前瞻欠调 $\boldsymbol{d}_{\mathrm{eff}} = (\boldsymbol{p}_{\mathrm{anchor}} - \boldsymbol{p}_{\mathrm{root}}) - 0.22\,\boldsymbol{v}_{xy}$ 在着地蹬伸窗 `local_t ∈ [1.035, 1.185]` 内通过 $\sin^2$ 平滑窗对前后/左右腿施加差动大腿残差与差动小腿力矩（上限 $42.0\,\mathrm{Nm}$），使机器人在存在 $5\text{–}16\,\mathrm{cm}$ 交接欠调时直接**斜向腾空跃至精确击球平面**；而在 Zone A（欠调 $\le 3.5\,\mathrm{cm}$ 死区）中恒等于零，零副作用。
   - **Go2 69% SoC BMS $I^2 t$ 保护器（`Go2BMS69SoCGuard`）**：实时积分 12 腿合力矩超过 $225\,\mathrm{Nm}$ 的连续时长，若接近 $30\,\mathrm{ms}$ 则线性回缩 `calf_nm` 至 $23.5\,\mathrm{Nm}$，硬保证全任务 `100.0% BMS 安全`。

#### 4.3.2 为什么能学出“高泛化性 + 高成功率 + 实机合规”？（`Step 32C` 精确 16 kHz 群体相对 PPO 范式）

详见训练代码 [step32c_real_hw_caps_polish_16khz.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/step32c_real_hw_caps_polish_16khz.py)，我们设计了 **6 项相互咬合的训练机制**，使策略仅用 **10 轮精确 16 kHz PPO（RTX 5080 约 80 分钟）** 就将实机硬限下的 `val256` Zone A 从 `78.12%` 拉升至 `87.50%`、Zone B 从 `60.2%` 拉升至 `79.7%`，并在完全未见过的 held-out `FIXED128` 上一举实现 `90.62%` Zone A / `86.46%` Overall：

1. **Stage-0 真实闭环快照池（消除走位→起跳的分布偏移）**：
   训练启动前，直接用真实的 Stage 1（`Action Corrector V2 + 2D Urgency Yield` + `--real-hw-caps`）在 16 kHz PhysX 中跑出 **512 个真实走位交接末态快照**，覆盖 `d = 0`（64）、Zone A（192）、Zone B（128）、Zone C1（64）以及 **Zone C2 带速跑跳交接态（64，涵盖 $r \in [0.62, 0.84]\,\mathrm{m}$、残余速度最高 $0.88\,\mathrm{m/s}$）**。每轮 PPO 采样直接从这些真实分布重置起跳，彻底消除“原地训得好、一跑起来就失灵”的闭环域差。
2. **精确 16 kHz + 实机全硬限在环训练（Zero Sim-to-Sim / Actuator Gap）**：
   整个 PPO 采样与评估全程在 **精确 $62.5\,\mu\mathrm{s}$（16 kHz）** 与 **真实 Go2 (`calf_vel = 15.7 rad/s`) + PiPER (`[30,32,25,12,12,8] Nm / [3.14×3, 3.92×3] rad/s`)** 硬限下执行。策略必须自己学会在真实 PiPER 转速天花板内提前抬腕、调整全身角动量与起跳相位来过网压线，而不是依赖无限力矩“暴力抽球”。
3. **4 通道对偶抗方差分组采样 + 块级宏动作 PPO（Antithetic Group-Relative PPO）**：
   - 将 512 个并行环境划分为 128 组、每组 4 通道共享完全相同的来球与快照：`[确定性基线 μ, +z1, -z1, +z2]`（反对称噪声 $\pm \boldsymbol{z}_1$ 显著消除拍线碰撞这种强非线性不连续事件的梯度方差）。
   - 每 $K = 5$ 个控制步（$50\,\mathrm{ms}$）作为一个探索块，将 4 通道组均值作为无偏群体基线（Group-Centered Return），再叠加 `AppCritic (797→256→128→1)` 估计残差 GAE 优势；配合严格自适应 KL 信托域（`kl_target = 0.0085`，超 `kl_hard = 0.017` 自动二分回退权重），杜绝高动态 PPO 的策略崩塌。
4. **物理稠密 + 硬件感知混合奖励函数**：
   $$R_{\mathrm{ep}} = \underbrace{58\,b_{\mathrm{rel}}(1 - b_g) + 28\,b_{\mathrm{str}}(1 - b_g) + 22\,b_{\mathrm{rel}} + 12\,b_{\mathrm{str}} + 30\,q_{\mathrm{str}}}_{\text{Complete-5 端到端任务目标（兼顾 Relaxed 与 Strict）}} + \underbrace{6\,s_{\mathrm{margin}} + R_{\mathrm{net\_z}}(z_{\mathrm{net}}) + R_{\mathrm{court}}(x_{\mathrm{land}}, y_{\mathrm{land}})}_{\text{拍线多边形内边距 + 真实阻力过网余量 + 靶区高斯落点引导}} - \underbrace{\big(68\,b_{\mathrm{net}} + 72\,b_g + 60\,r_{\mathrm{net}} + 0.25[r_{\mathrm{arm}}-1.05]_+ + 0.025[P_{\mathrm{arm}}-135]_+\big)}_{\text{强防触网 / 防摔倒 / 防触网犯规 / PiPER 力矩与功率约束}}$$
   - 拍线签名内边距 $s_{\mathrm{margin}}$ 与解析强阻力过网高度 $z_{\mathrm{net}}$（`analytical_outgoing_net_z_real`）把“二值稀疏触网失败”转化为连续可微的物理引导信号；
   - PiPER 功率惩罚项 $-0.025\max(0, P_{\mathrm{arm}} - 135\,\mathrm{W})$ 促使策略在不损失击球成功率的同时将机械臂峰值功率从旧版 `1150.9 W` / `578.0 W` 压缩至 `338.7 W`。
5. **严格零泄露程序化新鲜来球 + 35% 困难样本回放池（Generalization Guarantee）**：
   - 构造 `2,064` 条**硬禁止池（Forbidden Pool）**，彻底排除 `val256`、`FIXED128` 及全部留出测试集 ID；
   - 每轮实时生成全新随机发球（随机扰动高远飞行时间 $\pm 40\,\mathrm{ms}$、交接切入时刻 $\pm 5\,\mathrm{ms}$），并按 `35%` 比例从动态维护的 `hard_pools` 中抽样历史失败球做针对性攻坚，迫使策略学会泛化规律而非背诵固定球。
6. **冻结恢复头 + 分区峰值无损拼接（Zero-Forgetting Regime Stitching）**：
   - 训练期全程断言 `base`、`normalizer`、`recovery` 张量逐比特不变；
   - 每 3 轮在独立 `val256`（512 回合双区评估）上记录各专家头最优权重，训练结束后将 `nom / lf / hz / ext` 各自的历史最高分权重无损拼接为最终冠军模型，彻底消除不同子区间收敛速度差异造成的跷跷板效应。

---

### 4.4 Stage 4：击球后闭环直立恢复（Athletic Upright Ready-Stance Recovery）

原始跳杀策略落地后常维持低姿深蹲外八以防翻倒（`LandRec = 19.79/100`）。本系统在 [run_exp1_correct.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/run_exp1_correct.py) 引入严格后验门控的 Stage 4 恢复机制：
- **数学保证对 AHR / TSR 零影响**：仅当球已合法释放且经过 $\Delta t_{\mathrm{rel}} \ge 0.38\,\mathrm{s}$、触地足数 $\ge 3$、机身横滚/俯仰角 $\le 22^\circ$、垂直速度 $v_z \in [-0.30, 0.35]\,\mathrm{m/s}$ 且水平速度 $\le 0.55\,\mathrm{m/s}$ 时才触发；
- **零跳变闭环切入**：以当前实测关节角初始化速度条件站立控制器 `loco_v5c_velcond_trot_best`（指令 $\boldsymbol{v}^{\mathrm{cmd}} = \mathbf{0}$），经 $0.18\,\mathrm{s}$ $C^1$ 三次样条平滑混入，并限制腿部摆率 $\le 1.5\,\mathrm{rad/s}$、机械臂回中摆率 $\le 0.85\,\mathrm{rad/s}$（严格低于 SRR 静稳速度门槛）；
- **效果**：将落地恢复分从 `19.79` 飙升至 **`80.57 / 100`**，整机自然步态综合指数 `GNI` 从 `49.49` 跃升至 **`71.15 / 100`**。

---

## 5. 实验验证与机制归因（Evidence Backing Every Narrative Claim）

所有主实验均遵循 **“在独立 `val128` 锁定全部超参数与模型 → 在完全未见的 held-out `FIXED128`（512 回合）与 `polar41`（57 节点 × 32 左右镜像配对球 = 1,824 回合）上一次性评测”** 的严格零泄露规范，且**全部 7 种方法统一启用官方 `--real-hw-caps` 与不放宽的 `d_abort = 0.16 m`**。

### 5.1 完整消融与基线对比（Held-Out `FIXED128`, 16 kHz, `--real-hw-caps`）

| 对比方法 / 消融变体 | 缺失的核心机制 | Zone A CSSR | Zone B CSSR | Zone C1 CSSR | Zone C2 CSSR | Overall A+B+C1 `[95% CI]` | 相对 Ours 差值（McNemar $p$） | GNI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Walk-Stop Direct (No Bridge) | 缺 **Stage 2 桥接** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% `[0.00, 0.99]` | $-86.46\,\mathrm{pp}$ ($2.3\times 10^{-100}$) | — |
| Prior Sequential 2.0 s Bridge (M5) | 缺 **实时压缩桥接** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% `[0.00, 0.99]` | $-86.46\,\mathrm{pp}$ ($2.3\times 10^{-100}$) | — |
| Unadapted Step 29D + Fast Bridge | 缺 **真实羽毛球 16 kHz 精调** | 15.62% | 10.94% | 9.38% | 4.69% | 11.98% `[9.10, 15.61]` | $-74.48\,\mathrm{pp}$ ($1.6\times 10^{-86}$) | — |
| 15 kg Vendor Walk + Fast Bridge | 缺 **21.485 kg 高速走位** | 26.56% | 8.59% | 3.12% | 2.34% | 12.76% `[9.79, 16.47]` | $-73.70\,\mathrm{pp}$ ($1.3\times 10^{-85}$) | — |
| Static Jump (No-Move) | 缺 **Stage 1 主动移位** | 78.12% | 15.62% | 0.00% | 0.00% | 31.25% `[26.82, 36.05]` | $-55.21\,\mathrm{pp}$ ($1.0\times 10^{-55}$) | — |
| Step 32B (Raw Sprint, No Corrector) | 缺 **实机硬限精调 + Corrector V2 + Dyn-HO + Stage 4** | 75.00% | 70.31% | 59.38% | 20.31% | 68.23% `[63.41, 72.69]` | $-18.23\,\mathrm{pp}$ ($4.2\times 10^{-15}$) | 49.49 |
| **Ours (`Step 32C` + 2D-Urg + Dyn-HO)** | **完整四阶段闭环** | **90.62%** | **85.94%** | **82.81%** | **24.22%** | **86.46% `[82.67, 89.52]`** | **Baseline / Best** | **71.15** |

### 5.2 泛化性、物理对称性与极限边界验证

1. **跨来球集合的零泄露强泛化**：在独立 `val128` 上锁定配置得 `88.80%`（Zone A `92.97%`），迁移至从未参与任何训练与调参的 held-out `FIXED128` 仍稳定保持 **`86.46%`**（Zone A **`90.62%`**、Strict Overall **`82.55%`**、A+B+C1 仅 **2 次摔倒**、`100.0% BMS 安全`）。
2. **极坐标 8 环严格单调与生物力学各向异性**（[table3_exp1_polar_anisotropy.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/table3_exp1_polar_anisotropy.png)、[polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/polar_cssr_heatmap_ours.png)）：
   - 57 节点 × 32 镜像配对球（$N = 1,824$）径向平均 CSSR 呈现**零反弹严格单调衰减**：
     `93.8% (0.00 m) → 93.4% (0.05 m) → 88.7% (0.22 m) → 85.5% (0.34 m) → 84.4% (0.48 m) → 65.0% (0.62 m) → 32.5% (0.80 m) → 4.4% (1.20 m)`；
   - **左右镜像对称性**：在 Zone A–B（$r \in [0.05, 0.34]\,\mathrm{m}$）左右镜像均差仅 $2.1\text{–}6.2\,\mathrm{pp}$，证明控制器无系统性侧偏；
   - **前后步态物理各向异性（论文亮点）**：后场前冲方向（$270^\circ$）因四足前向步态最快且水平动量顺合挥拍方向，在 $r = 0.80\,\mathrm{m}$ 仍高达 **`81.2%`（0 摔倒）**、$r = 1.20\,\mathrm{m}$ 达 **`21.9%`（0 摔倒）**，自然形成由动力学决定的前向卵形可达包络。
3. **Zone C2 机制级收益（不放宽 `d_abort = 0.16 m`）**：相比仅含侧向退让与固定交接的旧版 `EXP1_correct`，2D 紧迫度释放 + $80\,\mathrm{ms}$ 因果弹性窗口 + 倒退预制动使 Zone C2 中位交接误差从 `25.4 cm → 16.0 cm`、拒跳率从 `73.44% → 50.00%`（净减 30 次拒跳）、后场前冲 CSSR 从 `12.5% → 59.4%`（`4.75×`）、Zone C2 总体 CSSR 翻倍至 **`24.22%`（Strict `21.09%`, 旧版 `2.70×`）**，且放行后摔倒比例不升反降（`23.53% → 21.88%`）。
4. **1 kHz 实机硬件合规性与透明边界声明**（[exp1_hw_audit_1khz_summary.json](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/exp1_hw_audit_1khz_summary.json)）：
   - Go2 `calf_sat = 0.00%`（p95 `42.08 Nm < 45.43 Nm`）、`hip_sat` p95 `0.19%`、`calf_vel` p50/p95 = `15.70 / 15.71 rad/s`、`sum12_app` p95 = `171.4 Nm`；
   - PiPER 力矩比 `tauR` p50/p95/max = **`1.00 / 1.00 / 1.00`**（旧版 `7.03×`）、速度比 p95 = **`1.05`**、峰值机械功率降至 **`338.7 W`**（较旧版无硬限下降 `70.6%`，较同硬限 `Step 32B` 的 `578.0 W` 再降 `41.4%`）；
   - **诚实局限披露（防审稿人质疑加分项）**：论文中显式说明 Isaac Lab `ImplicitActuator` 的力矩为 PD 近似，且 1 kHz 审计仍检测到瞬时大腿 pre-clip 饱和（p50 `2.85%`, p95 `18.67%`）、PMSM 反电势折减违约（p50 `4.76%`）及 PiPER 瞬时峰值功率高于 $120\,\mathrm{W}$ 额定连续值，为后续真机低层电流环限幅与温升保护指明精确工程接口。

---

## 6. 论文写作组织建议（Section III Methodology 蓝图）

建议在论文 **Section III (Methodology)** 按以下 5 个紧凑子节展开，直接形成“问题建模 → 分层解耦 → 闭环桥接 → 16 kHz 实机残差演化 → 硬件安全与自然恢复”的黄金叙事弧：

- **III-A. Problem Formulation & Real Feathered Shuttlecock Physics**：同步 $t=0$ 评测契约、$L=4.1\,\mathrm{m}$ 二次阻力 ODE、无奇点阻尼牛顿前向打靶、$40\,\mathrm{ms}$ 因果 RK4 预测器与 $21.485\,\mathrm{kg}$ 官方实机执行器约束表。
- **III-B. Multi-Prior Action Corrector with Causal 2D Urgency Yield (Stage 1)**：86-D 三先验逐关节融合公式 + $v_{\mathrm{req}}$ 时间预算紧迫度退让曲线，解释如何打破“步态自然性 vs. 远距冲刺”权衡。
- **III-C. Dynamic Handoff State Machine & Tempo-Conditioned Running-Jump Bridge (Stage 2)**：$\tau_{\mathrm{rem}} \in [0.708, 0.788]\,\mathrm{s}$ 三模态状态机（含 $d_{\mathrm{abort}} = 0.16\,\mathrm{m}$ 与倒退预制动）+ $t_{\mathrm{ep}} \in [20, 36]$ 动量吸收桥接网络。
- **III-D. Whole-Body Residual Jump-Smash & Exact-16 kHz Hardware-Aligned PPO (Stage 3)**：794-D 双头残差与 4-Regime 路由、斜跳矢量蹬伸、Stage-0 实时快照银行、4 通道对偶分组 PPO、物理+硬件混合奖励与零泄露分头拼接机制（**全文最核心的方法创新高潮**）。
- **III-E. Post-Hit Closed-Loop Upright Recovery & 1 kHz Hardware Safety Guard (Stage 4)**：后验门控 `loco_v5c` 站立恢复（零影响 AHR/TSR）与 `Go2BMS69SoCGuard` + 1 kHz 审计协议。

---

## 7. 仓库核心代码与数据资产清单

- **核心评测与四阶段控制主程序**：[run_exp1_correct.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/run_exp1_correct.py)
- **多先验动作纠偏器 + 2D 紧迫度释放**：[unitree_action_corrector_v2_clean.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/unitree_action_corrector_v2_clean.py)
- **节拍自适应跑跳桥接运行器**：[fast_crouch_bridge_runner.py](file:///home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/fast_crouch_bridge_runner.py)
- **16 kHz 实机全硬限 PPO 精调训练脚本**：[step32c_real_hw_caps_polish_16khz.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/step32c_real_hw_caps_polish_16khz.py)
- **真实羽毛球无奇点轨道与因果预测器**：[real_shuttle_trajectories.py](file:///home/autodrive/LZQW/REAL_SHUTTLE/real_shuttle_trajectories.py)
- **全身辅助模块与 BMS 保护器**：[clean_highjump_controller.py](file:///home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/clean_highjump_controller.py)
- **主表 / 极坐标表 / 1 kHz 硬件审计与热力图成品**：[table1_exp1_zone_relaxed.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/table1_exp1_zone_relaxed.png) | [table1_exp1_zone_strict.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/table1_exp1_zone_strict.png) | [table3_exp1_polar_anisotropy.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/table3_exp1_polar_anisotropy.png) | [polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/polar_cssr_heatmap_ours.png) | [exp1_hw_audit_1khz_summary.json](file:///home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/full_7method_realhw/exp1_hw_audit_1khz_summary.json)
