# 基于实测校准 Go2-PiPER 整机模型的动捕驱动全身普通羽毛球击球：方法描述与训练方案

> **适用模型**：[Go2_Piper_measured_calibrated.usda](./assets/Go2_Piper_measured_calibrated.usda)（无损覆写实测上游 [Go2_Piper_measured.usdc](file:///home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured.usdc)，整机校准总重 **`21.470 kg`**）
> **代码工程**：`/home/autodrive/LZQW/experiments/eth_normal_hit/`（完全独立于跳起扣球工程，零修改既有资产与训练代码）
> **状态**：工程已构建并完成纯 CPU 验证（`11/11` 单元测试与 USD 引用/碰撞/惯量校验全过），**尚未启动训练**。

---

## 第一部分：方法描述（Method Description）

### 1.1 系统平台与实测校准动力学建模

本方法面向搭载 **AgileX PiPER 6-DoF 轻型机械臂** 与 **AXFORCE80 羽毛球拍** 的 **Unitree Go2 EDU** 四足移动操作平台（总计 **18 个驱动自由度**：12 个 Go2 腿部关节 + 6 个 PiPER 臂部关节），在 **100 Hz** 控制频率（$\Delta t = 0.01\,\text{s}$）下实现全场地跑位、动态平衡与挥拍击球的统一全身控制。

为缩小 Sim-to-Real 动力学与几何误差，我们在不修改原始上游资产的前提下，构建了由 [measured_weights.json](./assets/measured_weights.json) 驱动的参数化无损 USD 覆写层 [Go2_Piper_measured_calibrated.usda](./assets/Go2_Piper_measured_calibrated.usda)（由 [build_calibrated_robot_usd.py](./assets/build_calibrated_robot_usd.py) 自动通过网格积分、平行轴定理与惯量张量特征分解生成）：

1. **实测安装运动学**：
   - 转接盒固定关节 `PlateMount`（`Go2/base -> MountPlate`）位于 `(-22.02, -0.22, +107.10) mm`，臂座固定关节 `MountJoint`（`MountPlate -> Piper/base_link`）位于 `(+5.00, 0, +21.60) mm`，机械臂基座相对 `Go2/base` 净原点为 **`(-17.02, -0.22, +128.70) mm`**（较早期 `v4_r3` 模型后移 `6.70 cm`、抬高 `5.87 cm`）。
   - 该布局使约 `4.4 kg` 上装重心更贴近躯干中心（降低前腿静态俯仰力矩），同时将站立前向击球（$|n_x|>0.75$，$z_{\text{base}}=0.34\,\text{m}$）的甜点可达高度抬升至 `p95 ≈ 1.28 m`、`max ≈ 1.57 m`。
2. **分部件实测/积分质量与惯量校准（整机 `21.470 kg`）**：
   - `/World/Go2/base`（**`7.692 kg`**）：裸机躯干 `7.277 kg` 与宇树 Orin NX 高算力拓展坞 `0.415 kg`（包络中心 `(-24.52, -0.22, +71.25) mm`）按平行轴定理合并，$\text{CoM}=(+17.67,-0.01,-0.98)\,\text{mm}$，$I=(0.02831, 0.10726, 0.11510)\,\text{kg}\cdot\text{m}^2$。
   - `/World/MountPlate`（**`0.585 kg`**）：6061-T6 铝合金壳体（4 个水密实体总体积 `114.66 cm³` $\times 2.70\,\text{g/cm}^3 = 0.310\,\text{kg}$）+ 不锈钢紧固件/铜柱 `0.025 kg` + 盒内 PiPER 24V DC-DC 稳压电源模块与线束 `0.250 kg`。
   - `/World/Piper/link6`（**`0.047 kg`**）：官方 `link6`（`0.007 kg`）与实测末端法兰 `flange_link`（`0.040 kg`）合并。
   - `/World/Racket`（**`0.173 kg`**）：AXFORCE80 穿线+手胶球拍（`0.088 kg`）与 R2 快拆夹具（`0.085 kg`，由 15 个 R2 CAD 零件积分惯量分布），并将 `/World/Racket/Clamp` 碰撞包络精准修正为 `link6` 系 $Z\in[11.5, 59.6]\,\text{mm}$，消除原模型 `8.5 mm` 腕部碰撞交叠，确保与 `flange_link` 保持 `+1.00 mm`、与 `link5` 保持 `+12.50 mm` 净空。
3. **执行器硬件包络**：
   - Go2 腿部（`kp=28.0, kd=0.75`）：髋/大腿力矩上限 `23.7 N·m`、转速 `30.1 rad/s`；小腿采用 `35.0 N·m`（实机峰值 `45.4 N·m`，预留 BMS 电流裕度）、转速 `15.7 rad/s`。
   - PiPER 机械臂（`kp=80.0, kd=4.0`）：按真机力矩上限 `(30, 32, 25, 12, 12, 8) N·m` 与转速上限 `(3.14, 3.14, 3.14, 3.92, 3.92, 3.92) rad/s` 约束。
   - 初始复位采用碰撞安全待机举拍姿态 `badminton_ready_arm_rad = [0.0787, 1.2010, -2.5854, -0.1565, -1.0569, 0.1353] rad`（球拍中心 `world_z ≈ 1.56 m`，完全避开拓展坞与转接盒）。

---

### 1.2 动捕驱动多目标击球任务建模（无主动感知）

借鉴 ETH Zurich（*Science Robotics*, 2025）的全身羽毛球击球范式，并结合本平台**光学动作捕捉（Mocap）实时提供 3D 羽毛球位置与机身场地坐标**的部署条件，我们移除了立体相机 FoV 盲区、运动模糊掉检与主动抬头盯球激励，使策略专注于高速跑位、满载平衡与精准挥拍：

1. **多拍连击回合设计**（[eth_normal_hit_env.py](./eth_normal_hit_env.py)）：
   - 单回合包含 **$M = 6$ 个连续击球目标**，首拍时刻 $T_1 \sim \mathcal{U}(1.5, 2.1)\,\text{s}$，相邻击球间隔 $\Delta T \approx 2.0\,\text{s}$，末拍后留 `1.0 s` 缓冲（总回合时长 `13.10 s`）。
   - 同时保留 **`10%` 静止待机环境**（全回合无目标）与 **`8%` 随机空档**，迫使策略在有球时爆发跑动挥拍、无球时平稳回中待机。
   - 己方场地坐标对齐 `court_net_v4.json`（球网平面 $x_{\text{net}} = 1.50\,\text{m}$，网高 $1.524\,\text{m}$，己方待机中心 `(-0.50, 0.00) m`）。满难度站立击球采样包络标定为：
     $$x^* \in [-2.10,\, 1.00]\,\text{m},\quad y^* \in [-1.85,\, 1.85]\,\text{m},\quad z^* \in [0.78,\, 1.30]\,\text{m}$$
     相邻目标最大步距限制为 `2.20 m`。
2. **羽毛球气动轨迹库与弹道一致回球指令**（[shuttle_perception.py](./shuttle_perception.py)）：
   - 羽毛球飞行遵循二次空气阻力方程 $\dot{\mathbf{v}}_b = \mathbf{g} - k\,\|\mathbf{v}_b\|\,\mathbf{v}_b$，支持 `quadsmash_v2`（$k = 0.0254423\,\text{m}^{-1}$，对齐 16 kHz `FullRacketEnvV4` 物理评测）与 `eth_real`（气动特征长度 $L \in [3.7, 4.5]\,\text{m}$）双模式，通过四阶龙格-库塔（RK4）预生成 `2048` 条来球轨迹池。
   - 对每个采样击球点 $\mathbf{p}^*_{\text{EE}}$ 与来球速度 $\mathbf{v}_{\text{in}}$，随机采样对方落点 $(x_{\text{aim}}, y_{\text{aim}}) \in [2.6, 6.2] \times [-1.6, 1.6]\,\text{m}$，反向求解既满足净空过网（网面过网高度 $\ge 1.824\,\text{m}$）又满足弹性碰撞模型（恢复系数 $e = 0.72$）的弹道一致拍面指令 $(\mathbf{n}^*_{\text{EE}}, \mathbf{v}^*_{\text{EE}})$，挥拍速度范围 `1.8–6.2 m/s`。
3. **严格因果动捕感知与速度滤波**：
   - 在线部署与仿真评测中，动捕仅提供 100 Hz 3D 球位置 $\mathbf{p}_b(t)$（可叠加 $\sigma = 4\,\text{mm}$ 位置噪声与 `10 ms` 传输延迟 DR）。
   - `MocapShuttleTracker` 采用**零相位滞后的二阶向后差分 + 气动物理预测融合滤波**：
     $$\hat{\mathbf{v}}_t = 0.75 \cdot \frac{3\mathbf{p}_t - 4\mathbf{p}_{t-1} + \mathbf{p}_{t-2}}{2\Delta t} + 0.25 \cdot \big(\hat{\mathbf{v}}_{t-1} + \mathbf{a}_{\text{aero}}(\hat{\mathbf{v}}_{t-1}, k)\,\Delta t\big)$$
     连续观测 $\ge 4$ 帧来球后，执行因果 RK4 前向积分预测击球点、击球时刻 $T$ 与回球指令（训练中叠加 `0.05–0.14 s` 锁定期与 `1.2 cm` 预测误差 DR）。

---

### 1.3 非对称前瞻观测空间（104D Actor / 132D Critic）

策略采用**非对称 Actor-Critic（Asymmetric Actor-Critic）**框架：Actor 仅接收部署时 100% 可获取的严格因果本体与动捕观测；Critic 额外接收仿真特权量与 ETH Table S3 前瞻 MDP 信息，大幅降低多目标长时域价值估计方差。

| 模块 | 维度 | 内容与坐标系 | Actor (104D，含噪声) | Critic (132D，无噪声) |
| :--- | :---: | :--- | :---: | :---: |
| 机身动捕与 IMU | 13 | 机身系线速度 $\mathbf{v}_b(3)$、角速度 $\boldsymbol{\omega}_b(3)$、投影重力 $\mathbf{g}_b(3)$、朝向单位向量 $\mathbf{h}_{xy}(2)$、场地平面坐标 $\mathbf{p}_{\text{court},xy}(2)$ | ✓ | ✓ |
| 关节与历史动作 | 54 | 18 关节偏置 $\mathbf{q}-\mathbf{q}_0(18)$、关节速度 $\dot{\mathbf{q}}(18)$、上一拍动作 $\mathbf{a}_{t-1}(18)$ | ✓ | ✓ |
| 足端与实时球拍 | 13 | 4 足触地标志 $(4)$、机身系球拍甜点位置 $\mathbf{p}_{\text{rkt},b}(3)$、法向 $\mathbf{n}_{\text{rkt},b}(3)$、相对速度 $\mathbf{v}_{\text{rkt},b}(3)$ | ✓ | ✓ |
| 动捕实时球状态 | 13 | 机身系球位置 $\mathbf{p}_{\text{ball},b}(3)$、球速 $\mathbf{v}_{\text{ball},b}(3)$、有效标志 $(1)$、球-拍相对位置与相对速度 $(6)$ | ✓ | ✓ |
| 因果 RK4 截击指令 | 11 | 机身系甜点位置误差 $(\mathbf{p}^*_{\text{EE}}-\mathbf{p}_{\text{EE}})_b(3)$、目标拍面法向 $\mathbf{n}^*_{\text{EE},b}(3)$、目标挥拍速度 $\mathbf{v}^*_{\text{EE},b}(3)$、剩余击球时间 $t_{\text{rem}}(1)$、指令有效标志 $(1)$ | ✓ | ✓ |
| 球拍特权真值 | 9 | 场地系精确球拍中心位置 $(3)$、速度 $(3)$、法向 $(3)$ | — | ✓ |
| 域随机化特权量 | 5 | 附加质量、腿部库仑/粘性摩擦、PD 增益倍率、动作延迟标志 | — | ✓ |
| 前瞻 MDP 信息 | 14 | 本拍发球倒计时 $t_{\text{hidden}}(1)$、下拍倒计时 $t_{\text{hidden,next}}(1)$、下一拍目标指令 $(9)$、剩余拍数 $(1)$、本拍/下拍激活标志 $(2)$ | — | ✓ |

---

### 1.4 融合扣球框架的统一网络架构与一步世界模型

网络结构继承自既有跳起扣球工程（`E2_clean_move_highjump_c5`）验证有效的稳定设计，并结合 ETH 全身控制特性（[models.py](./models.py)）：

```mermaid
flowchart LR
    A["104D 因果动捕观测"] --> N1["RunningObsNorm (±8.0)"]
    N1 --> T["共享主干 MLP\n512 -> 256 -> 128\n(LayerNorm + ELU)"]
    T --> LH["解耦腿部头 leg_head\n128 -> 128 -> 12D"]
    T --> AH["解耦臂部头 arm_head\n128 -> 128 -> 6D"]
    T --> SH["状态相关方差头\nlog_std (18D)"]
    LH --> CAT["Concat + tanh 有界映射\n腿 ±0.70 rad / 臂 ±1.80 rad"]
    AH --> CAT
    CAT --> ACT["18-DoF 关节目标 q_cmd"]
    N1 --> WM["1-Step Transition World Model\n384 -> 384 (LayerNorm + SiLU)\n预测 Δobs, r, aux, V_obs"]
    CAT --> WM
    C["132D 特权前瞻观测"] --> N2["RunningObsNorm (±8.0)"]
    N2 --> VR["Reward Critic V_R\n512 -> 256 -> 128 -> 1"]
    N2 --> VC["4-Channel Cost Critics V_Ck\n512 -> 256 -> 128 -> 4"]
```

1. **共享主干 + 解耦腿/臂双头 + `tanh` 有界输出**：
   - 使用 Welford 在线归一化器 `RunningObsNorm`（截断至 $[-8, 8]$），分别维护 Actor（104D）与 Critic（132D）统计量。
   - Actor 采用 `Linear -> LayerNorm -> ELU` 三层主干 `(512, 256, 128)`，末端拆分为独立的 `leg_head (128 -> 128 -> 12)` 与 `arm_head (128 -> 128 -> 6)`，末层采用正交小增益初始化（`gain = 0.01`）并经 `tanh` 映射到 `[-1, 1]`，再按 `leg_action_scale = 0.70 rad`、`arm_action_scale = 1.80 rad` 叠加在安全待机关节角 $\mathbf{q}_0$ 上。该设计既避免了双 Actor 融合时的模式平均，又赋予腿部奔跑与臂部快速挥拍独立的梯度通路与初始探索方差（$\sigma_{\text{leg},0}=0.35$，$\sigma_{\text{arm},0}=0.45$），并配备状态相关对数标准差头（$\log\sigma \in [-3.2, 0.2]$）。
   - 支持无 PyTorch 依赖的纯 NumPy `.npz` 导出（含 `LayerNorm`、双头与 `tanh` 逐位一致验证，误差 `< 1e-5`）。
2. **特权奖励 Critic 与 4 路代价 Critic**：
   - $V_R(s_{\text{priv}})$ 与 $V_{C_1..C_4}(s_{\text{priv}})$ 均采用 `LayerNorm + ELU (512, 256, 128)`，采用 **Smooth-L1 损失**以抑制脉冲型击球高回报（单步高达 `+92`）引起的梯度尖峰。
3. **SuperMimic 风格一步动力学世界模型（`NormalHitTransitionWorldModel`）**：
   - 维护容量 `200,000` 的 GPU `TransitionRingBuffer`，每轮更新 `16` 次（`batch_size = 512`）。
   - 以归一化观测与动作 $(\tilde{s}_t, a_t)$ 为输入，经 `384 × 384 (LayerNorm + SiLU)` 预测归一化一步状态增量 $\Delta\hat{\tilde{s}}_t$、即时奖励 $\hat{r}_t$ 与 2 维物理辅助量 $\hat{\mathbf{u}}_t = [\text{upright}_{g_z},\; -\|\mathbf{p}_{\text{EE}} - \mathbf{p}^*_{\text{EE}}\|]$，并同步训练基于因果观测的价值桥接网络 $V_{\text{obs}}(\tilde{s})$ 拟合当前在策略 GAE 回报。

---

### 1.5 奖励函数与 4 路 N-P3O 硬件安全约束

完整奖励函数由 **ETH 脉冲核心任务奖**、**ETH 动力学正则** 与 **随课程自动退火的 Go2 工程塑形** 组成（[rewards.py](./rewards.py)）：

#### （1）ETH 定时单拍任务奖（Table S2, Eq. S3–S5 & S10）
在击球时刻窗口 $\delta_w(t)$（课程初段为 $T \pm 0.02\,\text{s}$ 均分，随难度 $d \in [0,1]$ 线性收缩至严格单步 $\delta(t_k - T)$）发放高频脉冲奖励：
$$r_{\text{hit}} = \delta_w(t)\,\Delta t\left[\frac{6400}{1 + \|\mathbf{p}^*_{\text{EE}}-\mathbf{p}_{\text{EE}}\|^2 / 0.04} + \frac{1200}{1 + (1 - \mathbf{n}^*_{\text{EE}}\!\cdot\!\mathbf{n}_{\text{EE}})^2 / 0.15} + \frac{1200}{1 + \|\mathbf{v}^*_{\text{EE}}-\mathbf{v}_{\text{EE}}\|^2 / 2.50} + \frac{400}{1 + e_{\text{defl}}^2 / 4.0}\right]$$
其中 $e_{\text{defl}}$ 为 ETH Eq. S10 出球偏转速度误差，完美击球单拍可获 `+92.0` 脉冲奖励。配合面向球网奖 $r_{\text{face}} = 0.6\Delta t \cdot \frac{1+\cos\psi}{2}$ 与无目标静止待机奖 $r_{\text{stand}} = 16.0\Delta t\cdot\mathbb{I}_{\text{idle}}\exp(-\|\mathbf{q}-\mathbf{q}_0\|_1 / (18\times 0.25))$。

#### （2）ETH 物理正则（Table S2 & Eq. S7）
- 腿/臂力矩平方（$-10^{-5}$）、关节加速度平方（$-10^{-6}$）、一阶/二阶动作变化率（腿 `-0.03`、臂 `-0.02`、二阶 `-0.005`）；
- 防跺脚冲击奖 $r_{\text{impact}} = -2\times 10^{-4}\Delta t\sum_i \|a_{z,i}\|^2$（ETH Eq. S7）；
- 非足端碰撞惩罚（`-2.0`）、软关节限位/85% 力矩与速度软越界惩罚、摔倒终止惩罚（`-15.0`）。

#### （3）面向 `21.47 kg` 满载 Go2 的工程塑形（`go2_mocap_ppo_wm` 启用，核心引导自动退火至 0）
- **跑位进度引导**（乘以 $1-d$，满难度自动归零）：朝目标前置站位 $(x^* - 0.28,\, y^*)$（适配实测臂基座后移 `6.7 cm` 后的中位前伸距）的靠近进度奖（`scale=2.2`）；
- **击球前 0.25 s 球拍廊道引导**（乘以 $1-d$，满难度归零）：抑制早期稀疏脉冲探索困难（`scale=3.2`）；
- **无主动感知平直姿态与满载步态卫生**：站高保持（目标 `0.315 m`，`scale=0.9`）、平直机身防倾仰（`-1.2 \cdot (g_x^2+g_y^2)`）、摆动足净空（`+0.7`）、后腿防拖拽（`-1.5`）、小腿防直腿锁死（$q_{\text{calf}} > -1.18\,\text{rad}$，`-2.0`）、击球后平稳回中（`+0.35`）与网前护栏（$x_{\text{base}} \le 1.08\,\text{m}$，`-4.0`）。

#### （4）4 路 N-P3O 硬件安全约束
每步计算 4 维非负代价向量 $\mathbf{c}_t \in [0, 5]^4$，由 4 路特权代价 Critic 估计折扣代价回报 $J_{C_k}$：
1. **`arm_current`**（$d_0=0.02, \kappa_0=1.5$）：PiPER 24V 总线电流估算 $|I_{\text{arm}}| \le 8.0\,\text{A}$（ETH Eq. 3–4）；
2. **`leg_bms`**（$d_1=0.02, \kappa_1=1.2$）：实机标定 Go2 69%-SoC BMS 防掉电护栏，同时监测 28V 总线电流 $\le 42\,\text{A}$ 与 12 腿关节总力矩 $\sum_{j=1}^{12}|\tau_j| > 225\,\text{N}\cdot\text{m}$ 的连续持续时长 $\le 30\,\text{ms}$（真机超过 `230 Nm / 60 ms` 会触发 BMS 保护断电）；
3. **`joint_limits`**（$d_2=0.01, \kappa_2=1.0$）：关节软限位余量 `0.08 rad` + 小腿防锁死角度 `-1.18 rad`；
4. **`net_safety`**（$d_3=0.005, \kappa_3=2.0$）：机身严格停留在己方半场 $x_{\text{base}} \le 1.08\,\text{m}$（距球网 `1.50 m` 保留 `0.42 m` 机身与挥拍安全余量）。

---

### 1.6 优化算法：N-P3O + 一步世界模型信赖域梯度 + 击球窗加权 + EMA

结合 ETH 的 **N-P3O（Non-negative Penalized Proximal Policy Optimization）** 与跳起扣球工程的 **SuperMimic 一步世界模型信赖域引导**，总优化目标为（[np3o.py](./np3o.py)）：
$$\mathcal{L}(\theta) = \underbrace{\mathcal{L}_{\text{PPO}}^{(w)}}_{\text{击球窗加权裁剪}} + \underbrace{\sum_{k=1}^{4} \kappa_k \max\!\Big(0,\; \mathcal{L}_{C_k}^{\text{clip}}(\theta) + \frac{(1-\gamma_c)J_{C_k} - d_k}{\sigma_{A_{C_k}}}\Big)}_{\text{N-P3O 4 路硬件约束惩罚}} + \underbrace{\lambda_{\text{wm}}\,\mathbb{I}_{\text{gate}}\,\mathcal{L}_{\text{WM}}^{\text{TR}}(\theta)}_{\text{一步 WM 信赖域引导}} + 0.8\,\mathcal{L}_{V_R}^{\text{SL1}} + 1.0\,\mathcal{L}_{V_C}^{\text{SL1}} - \beta_{\text{ent}}\mathcal{H}(\pi_\theta)$$

关键稳定机制：
1. **击球窗口样本加权（Hit-Window Upweighting）**：在 $t_{\text{to\_hit}} \in [-0.05, +0.35]\,\text{s}$ 关键挥拍帧赋权重 `2.5×`（其余步 `1.0×`，批内均值归一化为 `1.0`），防止大量普通跑动步稀释挥拍精度梯度。
2. **门控一步世界模型信赖域梯度**：仅当预热完成（`iter >= 15`）且世界模型预测误差满足 $\mathcal{L}_{\text{wm}} < 0.30$ 时开启；将 Actor 均值动作在行为动作周围做信赖域截断 $\tilde{a} = a_{\text{old}} + \text{clip}(\mu_\theta - a_{\text{old}},\, -0.025,\, +0.025)$ 后送入冻结的 WM，最大化 $\hat{r} + 0.4\,\hat{u}_{\text{upright}} + 0.5\,\hat{u}_{\text{close}} + \gamma V_{\text{obs}}(\tilde{s} + \Delta\hat{\tilde{s}})$（权重 $\lambda_{\text{wm}} = 0.015$）。
3. **精确超时 Bootstrapping**：回合超时截断（未摔倒）时，在 `_reset_idx` 复位前捕获终帧特权 Critic 观测计算 $V(s_{\text{final}})$ 进行无偏自举，避免多拍回合末端回报截断偏差。
4. **自适应 KL 步长 + KL 早停 + EMA + 零泄漏 `DEV_VAL` 选优**：
   - 自适应 KL 调度（目标 `KL = 0.012`，`lr ∈ [5e-5, 1.5e-3]`），单 epoch 平均 `KL > 0.030` 立即早停；
   - 持续维护 `decay = 0.995` 的 EMA 影子策略（同步归一化器）；
   - 每 `100 iter` 在固定种子的 `128` 场独立 `DEV_VAL` 网格上同时评估 Live 与 EMA 策略，以综合分 $\text{score} = 2.0\cdot \text{hit}_{10\text{cm}} + 1.0\cdot \text{hit}_{15\text{cm}} - 1.5\cdot \text{fall\_rate} - 0.01\cdot \text{pos\_err}_{\text{cm}}$ 择优保存 `best.pt` 与 `policy_numpy_best.npz`。

---

### 1.7 自动难度课程与域随机化（Sim-to-Real）

- **自动课程**（`difficulty: 0.20 → 1.00`）：统计每 `256` 次真实击球中误差 `< 15 cm` 的命中率；命中率 `≥ 65%` 升档 `+0.05`，`< 25%` 降档 `-0.02`。低难度时在待机点半径 `0.55 m`、高度 `[0.94, 1.18] m`、挥拍速 `2.2–4.2 m/s` 内采样且击球窗口为 `±20 ms`；升至 `1.00` 时全面覆盖全场、严格单步脉冲且所有引导塑形退火为 0。
- **域随机化**（围绕 `21.47 kg` 校准模型）：
  - 机身质量扰动 `[-1.0, +1.5] kg`（覆盖 `20.47–22.97 kg`，兜底实秤误差与不同电池/线束配置）；
  - CoM 等效滚转/俯仰外力矩 `±1.4 / ±1.6 N·m`；
  - 腿/臂库仑与粘性减速器摩擦、PD 增益 `±14%~25%` 漂移、`50%` 概率 1 步（`10 ms`）动作延迟、编码器零偏 `0.008 rad`、动捕 `4 mm` 位置抖动与 `10 ms` 流延迟、每 `4 s` 随机 `≤ 0.45 m/s` 水平推扰。

---

## 第二部分：分阶段可执行训练方案（Training Plan）

> 硬件基准：单卡 **RTX 5080 16 GB**，`num_envs = 1024`，`steps_per_iter = 48`（每 iter `49,152` 步 = `491.52 s` 仿真经验）。

### 阶段总览

| 阶段 | 目标 | 核心配置 | 轮次 / 预计耗时 | 核心交付物 |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | 实秤校准（可选）+ 零训练预检 | `measured_weights.json` + CPU 单测 + Dry-Run | 5 分钟 | 校验通过的 `.usda` 与 `resolved_config.json` |
| **Stage 1** | **500 Hz 主策略全课程训练** | `go2_mocap_ppo_wm`，`dt=0.002 s`，`num_envs=1024` | `4000 iter`（约 `1.97e8` 步，~3.5–5 小时） | `runs/s1_measured_500hz/best.pt` |
| **Stage 2** | **1 kHz 高频物理 Sim2Real 精调** | 从 Stage 1 `best.pt` 续训，`dt=0.001 s`，满难度全 DR | `+1500 iter`（~2.5–3.5 小时） | `runs/s2_measured_1khz/best.pt` + `.npz` |
| **Stage 3** | **三模式闭环验收评测（含 16 kHz 物理过网）** | `court_grid` + `gait_sweep` + `physx16khz`（EMA 权重） | ~15–25 分钟 | 3 份 JSON 验收报告 |
| **Stage 4** | 消融对比 & 真机分级上线 | `eth_mocap_np3o` / `ppo_only` / 实机低速→拉锯→双技能路由 | 按需 | 真机部署包 & 论文消融数据 |

---

### Stage 0：上线前准备与可选实秤校准

1. **（若已称重实物）更新实测重量并一键刷新校准模型**：
   编辑 [measured_weights.json](./assets/measured_weights.json) 后运行：
   ```bash
   /home/autodrive/Isaac/env_isaacsim_gui/bin/python \
     /home/autodrive/LZQW/experiments/eth_normal_hit/assets/build_calibrated_robot_usd.py
   ```
2. **执行纯 CPU 完整性预检（不消耗 GPU、不启动训练）**：
   ```bash
   /home/autodrive/Isaac/env_isaaclab/bin/python -m pytest -v \
     /home/autodrive/LZQW/experiments/eth_normal_hit/tests/test_eth_normal_hit_cpu.py

   /home/autodrive/Isaac/env_isaaclab/bin/python \
     /home/autodrive/LZQW/experiments/eth_normal_hit/train_eth_normal_hit.py \
     --preset go2_mocap_ppo_wm --output /tmp/eth_s0_check --dry-run-config
   ```
   确认打印 `robot_usd=.../Go2_Piper_measured_calibrated.usda` 且 `z_range=(0.78, 1.3)`。

---

### Stage 1：500 Hz 主策略从零训练（课程自动晋级 + WM + N-P3O）

#### 启动命令
```bash
/home/autodrive/LZQW/experiments/eth_normal_hit/run_train.sh \
  go2_mocap_ppo_wm s1_measured_500hz \
  --num-envs 1024 \
  --iterations 4000 \
  --physics-dt 0.002 \
  --seed 20261203
```
*(若显存余量充足，也可测试 `--num-envs 1536`；若需更保守显存，可降至 `--num-envs 768 --steps-per-iter 64` 保持同批量大小。)*

#### 过程监控与预期里程碑
监控 `runs/s1_measured_500hz/training_metrics.jsonl`：
- **Iter 0–400（站稳 + 近身挥拍建立）**：
  - `fall_rate` 应迅速降至 `< 5%`；
  - `wm_loss` 应在 `iter 30–100` 内跌破门控阈值 `0.30`，自动激活一步 WM 信赖域引导；
  - 近身 `hit_15cm` 突破 `65%`，课程 `difficulty` 开始稳步抬升（`0.20 → 0.50`）。
- **Iter 400–1800（全场奔跑与步态涌现）**：
  - `difficulty` 爬升至 **`1.00`**（全场解锁、击球窗收敛到严格单步、引导塑形退火至 0）；
  - `max_sum12_nm` 受 N-P3O `leg_bms` 约束压制在 `225 Nm` 护栏附近，`arm_current_a` 稳定在 `≤ 8.0 A`。
- **Iter 1800–4000（甜点精度、拍面朝向与挥拍速度收敛）**：
  - **Stage 1 合格门槛（`DEV_VAL` 独立 128 场面板）**：
    - `hit_10cm ≥ 75%`、`hit_15cm ≥ 88%`
    - `pos_err_cm ≤ 7.5 cm`、`ori_err_deg ≤ 12°`、`vel_err_mps ≤ 0.85 m/s`
    - `fall_rate ≤ 1.0%`、`max_arm_i_a ≤ 8.5 A`、`max_sum12_nm ≤ 230 Nm`

---

### Stage 2：1 kHz 高频物理精调与 Sim-to-Real 收口

Stage 1 使用 `500 Hz`（`dt=0.002 s`）兼顾探索速度；为贴近真机连续物理接触并减少高频脚底反弹与高速挥拍积分误差，从 Stage 1 的 `best.pt` 进行 `1 kHz`（`dt=0.001 s`）满难度精调：

#### 启动命令
```bash
/home/autodrive/LZQW/experiments/eth_normal_hit/run_train.sh \
  go2_mocap_ppo_wm s2_measured_1khz \
  --resume /home/autodrive/LZQW/experiments/eth_normal_hit/runs/s1_measured_500hz/best.pt \
  --init-weights-only \
  --no-curriculum \
  --physics-dt 0.001 \
  --num-envs 1024 \
  --iterations 1500 \
  --lr 1.5e-4 \
  --seed 20261204
```
- **设计要点**：
  - `--init-weights-only` 保留已学到的 Actor/Critic/ObsNorm 权重，重置优化器以较温和学习率 `1.5e-4` 精调；
  - `--no-curriculum` 直接锁在 `difficulty = 1.0`（纯 ETH 单步脉冲 + 零退火引导 + 满全场 + 全强度 DR）；
  - 精调结束后取 `runs/s2_measured_1khz/best.pt`（其自动同步导出的纯 NumPy 权重为 `policy_numpy_best.npz`）进入三模式评测。

---

### Stage 3：三模式闭环验收评测（默认使用 EMA 权重）

```bash
CKPT=/home/autodrive/LZQW/experiments/eth_normal_hit/runs/s2_measured_1khz/best.pt

# 1) 7x7 全场 49 网格命中率、朝向/速度/偏转误差、机械能耗与硬件峰值热图（ETH Fig. 3）
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" court_grid "" --use-ema

# 2) 距离 (0~2.0 m) 与时间紧迫度 (1.6~0.4 s) 步态自适应涌现测试（ETH Fig. 5）
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" gait_sweep "" --use-ema

# 3) 锁定 16 kHz (dt=6.25e-5 s) FullRacketEnvV4 真实球拍线碰撞 + 1.524 m 球网过网验收
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" physx16khz "" --use-ema --num-serves 64
```

#### 上真机前的量化通过线（Acceptance Gates）

| 评测模式 | 核心指标 | 建议达标线 | 说明 |
| :--- | :--- | :---: | :--- |
| `court_grid` (392 场) | `overall_hit_10cm_rate` | **≥ 80%** | 对应球拍甜点覆盖半径（~10 cm） |
| `court_grid` | `overall_mean_ee_ori_err_deg` / `defl_err` | **≤ 10°** / **≤ 1.2 m/s** | 保证回球方向与过网弧线稳定 |
| `court_grid` | `overall_fall_rate` | **≤ 0.5%** | 满载 `21.47 kg` 全场急停转向不摔 |
| `court_grid` | `max_arm_current_a` / `max_sum12_nm` | **≤ 8.0 A** / **≤ 225 Nm** | PiPER 24V 电源与 Go2 69%-SoC BMS 安全 |
| `gait_sweep` | 不同距离/时间 `duty_factor` 变化 | 单调自适应 | 近距离站立伸臂 → 中距离小跑 → 紧迫大步飞奔 |
| `physx16khz` (64 球) | `string_hit_rate` / `crossed_net_rate` | **≥ 85%** / **≥ 75%** | 纯位置动捕流 → RK4 规划 → 16 kHz 真实过网 |
| `physx16khz` | `robot_net_faults` / `body_ground_falls` | **0** / **0** | 零触网、零倒地、零穿模（`sweep_misses = 0`） |

---

### Stage 4：可选消融实验与真机分级部署

#### 1. 论文/技术报告推荐消融对照（直接复现）
- **消融 A（纯 ETH 原版奖励与 N-P3O，无 WM/塑形）**：`./run_train.sh eth_mocap_np3o abl_eth_np3o`
- **消融 B（无 WM、无 N-P3O 纯 PPO）**：`./run_train.sh go2_mocap_ppo_only abl_ppo_only`
- **消融 C（新实测模型 vs 旧 `v4_r3` 模型跨模型鲁棒性）**：评测时附加 `--robot-usd legacy_v4_r3` 或 `--robot-usd with_dock_raw`

#### 2. 真机安全部署流程（依托 [deployment_adapter.py](./deployment_adapter.py)）
1. **权重导出与推理**：直接加载 `policy_numpy_best.npz` 运行 `EthNormalHitDeploymentRuntime`（纯 NumPy CPU 推理 `< 0.3 ms`，满足 100 Hz 硬实时），通过 `unitree_smash_sim2real_test/sim2real_test/hardware_contract.py` 输出 Go2 SDK2 与 PiPER CAN 协议包。
2. **双技能协同**：通过 `BadmintonSkillRouter` 与既有跳起扣球策略并行挂接：
   - 前场高球（$x \in [0.75, 1.35]\,\text{m}, |y|\le 0.65\,\text{m}, z \ge 1.45\,\text{m}, t_{\text{rem}} \ge 0.55\,\text{s}$）→ 路由至 **跳起扣球策略**；
   - 全场站立可达球（$x \in [-2.40, 1.15]\,\text{m}, |y|\le 2.15\,\text{m}, z \in [0.70, 1.40]\,\text{m}, t_{\text{rem}} \ge 0.25\,\text{s}$）→ 路由至 **本普通击球策略**；
   - 其余时刻 → 平稳保持 `stand_ready` 回中待机。
3. **上机 4 步分级验收**：① 悬空架起验证 18 关节限位与力矩方向 → ② 原地静止待机验证 21.47 kg 站高与 BMS 电流（确认 `sum12 |tau| < 160 Nm`）→ ③ 动捕慢速手抛单球近身击球 → ④ 发球机全场多拍拉锯 + 高球触发跳起扣球切换。

---

### 附录：常见训练问题排查速查

| 现象 | 可能原因 | 对应调整手段 |
| :--- | :--- | :--- |
| 显存 OOM（RTX 5080 16GB） | 1024 并行环境 + PhysX 凸包缓存偏紧 | 降为 `--num-envs 768 --steps-per-iter 64`（保持同 batch 量） |
| `difficulty` 长期卡在 `< 0.4` | 初期腿部移动与挥拍协同慢 | 检查 `fall_rate`；若摔倒偏多先微降 `--lr 3e-4`；若不摔但够不到球可增大 `base_approach_scale` 至 `3.0` |
| `wm_loss` 始终 `> 0.30` 不激活 WM | 早期动作探索方差大导致状态跃变大 | 属正常自保护机制（门控防坏梯度污染），等 `iter 100–200` 步态稳定后自然降到 `0.15–0.25` 激活；也可显式测试 `--no-wm` 对比 |
| `max_sum12_nm` 频繁超过 `230 Nm` | 满载急停发力过猛 | 提高 `constraints.cost_kappas[1]`（如 `1.2 → 2.0`）或微调 `robot.go2_calf_effort_nm` 至 `32.0` |
| `physx16khz` 命中拍框过多 | 球-拍甜点偏置或高空来球速度预测滞后 | 核对 `MocapNormalHitCommandPlanner` 的 `drag_k` 与评测球一致（`quadsmash_v2`），并检查 `--target-z 1.05` 是否落在训练核心甜点区 `[0.94, 1.18] m` |
