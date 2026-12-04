# ETH Normal Badminton Hitting (`eth_normal_hit`) 最佳策略技术方案与评测报告

> **日期**：2026-12-04  
> **适用平台**：Unitree Go2 EDU + Orin NX 拓展坞 + 6061 铝盒/24V DC-DC + AgileX PiPER + `flange_link` + R2 夹具 + Li-Ning AXFORCE80（统一实测标定整机质量 **`21.470 kg`**）  
> **训练与评测环境说明**：本阶段全部训练（Stage 0 → 1 → 2 → 2B）与最终 3 套件基准评测运行于 **Colab GPU MuJoCo MJX**（Stage 0/1 为 `500 Hz`，Stage 2/2B 及评测为 `1 kHz` 解析弹性反弹 + RK4 空气动力学飞行）；与跳扣策略（`step22b_grand_champion`）的本机 **Isaac Lab / PhysX `16 kHz` `FullRacketEnvV4`** 尚未做跨域交叉验证，文末提供一键 PhysX 16 kHz 复验命令。

---

## 一、核心交付物清单与 SHA256 校验

所有最佳策略权重、评测报告与 AlphaZero `M_phys` 数据集归档于 `experiments/eth_normal_hit/runs/champion_final/`：

| 文件 | 大小 | 用途说明 | SHA256（前 16 位） |
| :--- | :---: | :--- | :--- |
| `runs/champion_final/policy_numpy_champion.npz` | `1.0 MB` | **综合总冠军（推荐首装）** `S2B iter_00400 [EMA]`，零依赖纯 NumPy 100 Hz 推理（与 PyTorch `max diff = 5.81e-7`） | `52e6d19fa5e30a12` |
| `runs/champion_final/champion.pt` | `13 MB` | 总冠军便携 PyTorch 检查点（已剥离 NumPy 2.x RNG、内置 `primary=ema`，兼容本地 `env_isaaclab` NumPy 1.x） | `4a678e9140a52930` |
| `runs/champion_final/policy_numpy_runnerup_it450_ema.npz` | `1.0 MB` | **高进攻亚军** `S2B iter_00450 [EMA]`，最高单拍合法回球率 `47.3%`（核心带 `49.8%`） | `bafae2083da630e9` |
| `runs/champion_final/runnerup_it450_ema.pt` | `13 MB` | 亚军便携 PyTorch 检查点（`primary=ema`，与 `.npz` 误差 `4.47e-7`） | `4dac6a0188b0c063` |
| `runs/champion_final/policy_numpy_it400_primary.npz` | `1.0 MB` | 最低姿态/拍速误差参考 `S2B iter_00400 [Primary]`（`ori=10.7°`, `vel=0.99 m/s`） | `6cb5d70268ea38ce` |
| `runs/champion_final/mjx_benchmark_report.json` | `44 KB` | 最终 `1 kHz` × 512 环境 × 3 套件完整评测 JSON（含高度分带、4 战术区、BMS、足端对称性） | `9c8d3fd8236e6511` |
| `runs/champion_final/m_phys_records_champion.jsonl` | `182 KB` | 总冠军实时导出的 `512` 条标准 `M_phys` 物理结果契约记录（供下游 AlphaZero MCTS 使用） | `8fab844408a31d96` |
| `runs/s2b_colab_mjx_1khz_ballistic/resolved_config.json` | `8.9 KB` | 最终冠军 Stage 2B 完整生效超参快照 | — |
| `runs/s3_eval_1khz_benchmark_s2/mjx_benchmark_report.json` | `58 KB` | Stage 1 与 Stage 2 同口径 `1 kHz` 对照基准 JSON | — |

---

## 二、技术方案总览

本方案将 **ETH Science Robotics (2025) 的全身协调羽毛球击球范式** 与 **本项目跳扣框架（`E2_clean_move_highjump_c5`）的网络与稳定性组件** 结合，并做动捕化与高层接口对齐改造：

1. **统一实测标定整机资产（`21.470 kg`）**
   - 配置文件：`assets/measured_weights.json`，生成器：`assets/build_calibrated_robot_usd.py`、`assets/export_calibrated_mjcf.py`。
   - 组成：Go2 躯干 + Orin NX 拓展坞（`7.692 kg`）、6061 铝盒 + 24V DC-DC（`0.585 kg`）、官方四腿+臂部 `base..link5`（`12.973 kg`）、`link6 + flange_link`（`0.047 kg`）、AXFORCE80 + 无碰撞重叠 R2 夹具（`0.173 kg`，与 `flange_link` 保留 `+1.0 mm` 净空）。
   - 控制与执行器（`100 Hz`, `dt = 0.01 s`, 18-DoF）：Go2 腿部按负载缩放设 `kp=42.0, kd=1.0`（髋/大腿 `23.7 N·m`、小腿 `35.0 N·m`）；PiPER 臂 `kp=80.0, kd=4.0`（力矩限幅 `(30, 32, 25, 12, 12, 8) N·m`，角速度限幅 `(3.14×3, 3.92×3) rad/s`）。

2. **光学动捕感知与在线 RK4 弹道反解（无主动感知）**
   - 室内动捕直出 3D 球位、球速与机身场地坐标（训练注入 `4 mm` 位置噪、`0.08 m/s` 球速噪、`12 mm` 预测噪、`10 ms` 流延迟与 `0.05~0.14 s` 轨迹锁定窗）。
   - 采用与跳扣同源的 `quadsmash_v2` 二次气动阻力（`k = 0.02544/m`）+ RK4 因果拦截器，结合弹性反弹（`e = 0.72`）与目标战术落点反解 `(p*_EE, n*_EE, v*_EE, T)`。
   - **任务与对齐升级**：单回合 `13.1 s` 连续 `6` 拍（间隔 `~2.0 s`）+ `10%` 静止待机；高度采样扩至 **80% 核心带 `[0.78, 1.30] m` + 20% 高球重叠带 `[1.30, 1.48] m`**；支持 `deep_left / deep_center / deep_right / front_drop` 3+1 战术区；`25%` 回合强制从跳扣落地 `wm_settle` 残态起步（倾角 `5°~10°`、滑速 `0.10~0.25 m/s`）。

3. **非对称 Actor-Critic + 解耦腿臂头 + 1-Step Transition World Model**
   - **Actor 输入（104D 严格因果，Welford `RunningObsNorm` 截断 `±8.0`）**：本体速度/角速/重力/朝向/场位（13D）+ 关节偏置/速度/上一拍动作/四足接触（58D）+ 实时球拍位姿速度（9D）+ 动捕球状态与相对拍心位速（13D）+ 目标击球指令与倒计时（11D）。
   - **Critic 输入（132D 特权）**：104D + 28D 特权信息（世界系球拍状态 9D + 域随机化参数 5D + 隐藏发球时间与下一拍预告 14D）。
   - **网络架构**：Actor 采用共享 `LayerNorm + ELU` 主干 `(512, 256, 128)` + **解耦腿头 `(128→128→12)` 与臂头 `(128→128→6)`** + `tanh` 饱和动作界（腿 `±0.75 rad`、臂 `±1.80 rad`），每关节独立可学习 `log_std`；搭配 1 个奖励 Critic `V_R` + 4 通道成本 Critic `V_C`（Smooth-L1 损失）与 SuperMimic 风格单步世界模型（`LayerNorm + SiLU`, `384×384`，`wm_loss < 0.30` 门控 + `wm_trust_da = 0.025` 信赖域梯度引导）。

4. **奖励函数、4 通道 N-P3O 安全约束与域随机化**
   - **核心瞬时击球脉冲（Stage 2B）**：精位置 `6400 (σ=0.04)` + 粗位置 `1200 (σ=0.36)` + 拍面法向 `3000 (σ=0.003)` + 3D 拍速 `2800 (σ=0.60)` + 出球偏转 `4800 (σ=3.0)`（法向/拍速/偏转均乘距离门控 `prox_gate` 防空挥刷分），配合零基线步法跟踪、腾空步态、姿态高度与 ETH 正则化。
   - **4 通道 N-P3O 硬件约束**：`arm_current`（PiPER 24V `≤ 8.5 A`）、`leg_bms`（Go2 69% SoC BMS：`28V ≤ 42 A` 且 `sum12 > 225 N·m` 持续 `≤ 30 ms`）、`joint_limits`（关节软限位 `0.08 rad` + 小腿防锁死 `q_calf ≤ -1.00 rad`）、`net_safety`（机身严禁超过 `x = 1.08 m`）。
   - **域随机化**：附加质量 `[-1.0, +1.5] kg`、质心偏载力矩、每 `4 s` 随机推搡 `≤ 0.45 m/s`、减速器摩擦、宽幅腿部 PD 随机化（`kp×[0.72, 1.15], kd×[0.65, 1.55]` 覆盖跳扣 `settle_kd = 1.45`）、50% 概率 1 帧动作延迟与编码器/IMU 噪声。

5. **4 类高层与跳扣切换标准接口（`deployment_adapter.py`，CPU 单测 `12/12` 全通过）**
   - `LowLevelCommand` + `PDGainRampMixer`（切换时 `80 ms` 刚度/阻尼/力矩上限斜坡过渡 + `inverse_map_prev_action` 跨尺度逆映射）
   - `MocapNormalHitCommandPlanner` + `assemble_single_actor_obs`（双流观测独立刷新）
   - `SkillProtocol` + `PolicyRouter` / `HeightFSMRouter`（预留 `1.42~1.48 m` 高度重叠区与跳扣前冲防撞网门槛 `base_x ≤ 0.90 m`）
   - `make_m_phys_record`（12 字段标准物理结果契约）

---

## 三、四阶段训练演进与 `1 kHz` 统一基准评测结果

评测口径：Colab GPU MuJoCo MJX **`1 kHz`（`dt = 0.001 s`）× 512 并行环境**、关闭 DR/噪声、单拍严格判定、对方单打场地边界 `x ∈ (1.50, 8.20] m, |y| ≤ 2.59 m`，网高 `1.524 m`：

| 阶段 / 候选 | 综合分 | S1 `<10cm` / `<12cm` | S1 位置 / 拍面 / 拍速误差 | S1 过网率 / **合法回球率** | S1 战术命中 (`y` 相关) | S1 跌倒 / BMS 峰值 | **S2 100% 跳扣接管**（合法 / 跌倒） | **S3 13.1 s 6 拍连打**（合法 / 跌倒） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 全向步法 (`500 Hz`, 500 it) | — | 步法预训 | CPU 5 向 `brem=1.2~16.9 cm` | — | — | `0.0%` / `164.0 N·m` | — | — |
| Stage 1 全场初版 (`s1/best [ema]`) | `53.18` | `85.0%` / `88.9%` | `7.3 cm` / `30.4°` / `2.44 m/s` | `13.1%` / **`7.8%`** | `32.5%` (`+0.13`) | `0.0%` / `142.5 N·m` | `6.6%` / `0.0%` | `6.8%` / `0.4%` |
| Stage 2 1 kHz 严苛挥拍 (`s2/it600 [pri]`) | `80.75` | `85.7%` / `90.4%` | `7.4 cm` / `17.3°` / `1.27 m/s` | `53.3%` / **`29.7%`** (`3.8×`) | `28.3%` (`+0.14`) | `0.0%` / `147.9 N·m` | `24.8%` / `0.0%` | `28.3%` / `0.2%` |
| **Stage 2B 总冠军 (`champion.pt`, `it400 [ema]`)** | **`98.95`** | **`82.8%` / `86.9%`** | **`8.0 cm` / `12.1°` / `1.01 m/s`** | **`72.9%` / `43.6%`** (`5.6×`) | **`36.8%` (`+0.323`)** | **`0.0%` / `152.6 N·m`** | **`40.4%` / `0.0%`** | **`41.4%` / `1.17%`** (`3,072` 球) |
| **Stage 2B 亚军 (`runnerup_it450_ema.pt`)** | **`98.81`** | `76.0%` / `87.3%` | `8.7 cm` / `11.4°` / `1.00 m/s` | **`74.8%` / `47.3%`** (`6.1×`) | **`39.3%` (`+0.276`)** | **`0.0%` / `164.4 N·m`** | **`43.0%` / `0.0%`** | `39.7%` / `2.54%` (`3,071` 球) |

### 总冠军（`champion.pt`）分带与战术细项
- **高度分带（S1）**：
  - 核心带 `z ∈ [0.78, 1.30] m`（`n = 412`）：`<10cm = 85.9%`、`<12cm = 89.3%`、合法回球 **`45.9%`**（亚军 `49.8%`）、`pos = 7.6 cm`、`ori = 11.5°`。
  - 高球重叠带 `z ∈ [1.30, 1.48] m`（`n = 100`）：`<10cm = 70.0%`、`<12cm = 77.0%`、合法回球 **`34.0%`**（亚军 `37.0%`）、`pos = 9.9 cm`、`ori = 14.6°`。
- **左右战术分流（S1）**：`deep_left` 平均落点 `y = +0.538 m`（区命中 `51.6%`）、`deep_center` `y = +0.102 m`、`deep_right` `y = -0.562 m`（区命中 `53.8%`，亚军 `65.6%`），形成 **`1.10 m` 主动横向变线**；`front_drop` 网前轻放区命中率偏低（`4.3%`，平均落点 `x = 5.86 m`）。
- **安全与步态健康**：S1/S2/S3 全程 **BMS `>225 N·m` 违规 `0.0%`**（峰值 `152.6~178.0 N·m`，p95 `136.7~149.2 N·m`）、**过网禁区违规 `0.0%`**、机械臂电流峰值 `18.2~21.3 A`、四腿腾空对称性 `[49.5%, 53.8%, 66.4%, 68.2%]`。

---

## 四、失误漏斗诊断与局限性（透明说明）

对总冠军 S1 的 `512` 球做逐球拆解（基于 `m_phys_records_champion.jsonl`）：

```text
总来球 512 球 (100%)
 ├─ 13.1% (67 球)  未击中有效拍面 (> 12 cm 漏击)
 ├─ 14.1% (72 球)  击中拍面但下网 / 未过网 (net_clearance <= 0)
 └─ 72.9% (373 球) 成功打过球网
      ├─ 43.6% (223 球) 落入对方单打界内 ✅ 合法回球（落点中位数 x=5.67 m, |y|=1.11 m）
      └─ 29.3% (150 球) 过网但出界 ❌
           ├─ ~93% (~139 球) 偏出单打左右边线 (|y| > 2.59 m)  <-- 第一大瓶颈
           └─ ~7%  (~11 球)  打飞出底线 (x > 8.20 m)
```

**三项待改进点**：
1. **拍面偏航角（yaw）仍是首要瓶颈**：`12°` 拍面法向误差按反射定律会放大约 `2×` 成 `~24°` 出球偏角，在 `6 m` 飞行距离上直接造成出单打边线。下一轮精调建议在奖励中显式强化横向偏航角与 `v_out_y` 惩罚，将 `ori_err` 压到 `5°~7°`。
2. **`front_drop` 放网分化不足**：需在后续微调中提高 `front_drop` 采样占比（如 `12% → 25%`）或暂专注于三区底线拉锯。
3. **Sim2Sim 跨域验证待补齐**：当前训练与评测均在 **MuJoCo MJX `1 kHz`（解析反弹）** 下完成，尚未在与跳扣同源的 **本机 Isaac Lab PhysX `16 kHz`（真实刚体羽毛球 + 1.524 m 球网）** 下验证，零样本迁移可能存在接触与步态掉点。

---

## 五、快速验证与本机 Isaac Lab PhysX `16 kHz` 复验命令

```bash
# 1. CPU 单元测试（12/12）
PYTHONPATH=experiments python -m pytest -q experiments/eth_normal_hit/tests/test_eth_normal_hit_cpu.py

# 2. 纯 NumPy 推理校验（无需 PyTorch / Isaac Lab）
PYTHONPATH=experiments python -c "
import numpy as np
from eth_normal_hit.models import NumpyEthNormalHitPolicy
pol = NumpyEthNormalHitPolicy('experiments/eth_normal_hit/runs/champion_final/policy_numpy_champion.npz')
print('action shape:', pol.act(np.zeros(104, dtype=np.float32)).shape)
"

# 3. 本机 RTX 5080 Isaac Lab PhysX 16 kHz 真实羽毛球交叉校验（需本机 Go2_Piper_measured.usdc 资产）
/home/autodrive/Isaac/env_isaaclab/bin/python experiments/eth_normal_hit/eval_eth_normal_hit.py \
  --checkpoint experiments/eth_normal_hit/runs/champion_final/champion.pt \
  --mode physx16khz --num-envs 64 --use-ema
```
