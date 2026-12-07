# Go2 + PiPER 起跳扣杀球（`E2_clean_move_highjump_c5`）完整技术方案与评测报告

> **日期**：2026-12-07  
> **适用平台**：Unitree Go2 EDU + Orin NX 拓展坞 + 6061 铝转接盒 / 24V DC-DC + AgileX PiPER + `flange_link` + R2/R2.1 快拆夹具 + Li-Ning AXFORCE80（统一实测标定整机质量 **`21.4696 kg`**，[Go2_Piper_measured_calibrated.usda](../experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda)）  
> **仿真物理引擎**：本机 Isaac Lab / GPU PhysX **锁定 `16 kHz`（`dt = 62.5 µs`）** `FullRacketEnvV4`（5.2 g 刚体羽毛球 + 1.524 m 悬挂球网 + 真实拍线碰撞）  
> **关键里程碑**：新 `21.47 kg` 标定整机模型已全面超越旧 `20.71 kg` 历史最高纪录（`Step 22B T5`）——最新冠军 **`step28_it15_move_pb_champion.pt`** 在官方 `16 kHz` **`FIXED128`** 上达到 **原地 `REL_c5 = 84.38% (108/128)` / `STR_c5 = 78.91% (101/128)`**、**跑动助跑接管 `REL_c5 = 82.81% (106/128)` / `STR_c5 = 78.12% (100/128)`**、**小范围随机站位跑动 `REL_c5 = 82.81%` / `STR_c5 = 82.03% (105/128)`**，且 **100% 满足实机 69%-SoC Go2 BMS 安全保护（`128/128`）**。

---

## 一、核心交付物清单（`final_2147kg_calibrated_champion/`）

全部可复现权重、参考轨迹与官方 `16 kHz` 评测证据归档于 `experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/`（总计 `27.7 MB`，完整哈希见 [MANIFEST.json](../experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/MANIFEST.json)）：

| 文件 | 大小 | 用途说明 | SHA256（前 16 位） |
| :--- | :---: | :--- | :--- |
| `step28_it15_move_pb_champion.pt` | `9.0 MB` | **最新综合总冠军（推荐）**：4-Regime 因果门控跳扣策略（Step 28 `iter15`，原地+跑动联合最优） | `78d7a706866afe37` |
| `step27b_it08_move_robust_champion.pt` | `9.0 MB` | **Step 27b 里程碑**：跑动接管纯落地恢复强化版（`FIXED128` 原地 `83.59% / 77.34%`、跑动 `80.47% / 75.78%`） | `0378a6b96577ebd9` |
| `step26j_2147kg_champion_4regime.pt` | `9.0 MB` | **Step 26j 里程碑**：21.47 kg 首个超越旧 20.71 kg 纪录的 4-Regime 版本（`FIXED128` `80.47% / 75.00%`） | `9b17bb802d23f149` |
| `loco_ppo_v3_sim2real.pt` | `221 KB` | 前置全向跑动控制器（50 Hz，含减速器库仑摩擦 / 负载 / 延迟 Sim2Real DR，真机 Stage 8/9 对齐） | `10aee62f449dbd66` |
| `run_in_bridge_v4_2147kg.pt` | `288 KB` | **推荐助跑过渡桥（Bridge v4）**：配合 command-based arm slew fix 与 `bridge_anchor_x = -0.030` | `fa9efc2f65977001` |
| `run_in_bridge_v5_2147kg.pt` | `288 KB` | 备选助跑过渡桥（Bridge v5，`bridge_anchor_x = -0.016`） | `746959983feb141a` |
| `nom_ref_16khz_0_200_2147kg.npz` | `41 KB` | `21.47 kg` 模型 `tick 0..200` 标准 `16 kHz` 起跳参考状态（供 Bridge 交接对齐） | `d2d3a58809a4d62b` |
| `step28_it15_official_fixed128_native_metrics.json` | `1.8 KB` | Step 28 官方 `FIXED128` 原地起跳 `16 kHz` 评测 JSON | `de552a4403099581` |
| `step28_it15_official_fixed128_move_suite_summary.json` | `12 KB` | Step 28 官方 `FIXED128` 跑动三套件 `16 kHz` 评测 JSON | `591709749985f0f9` |
| `step28_val256_progress_summary.json` | `20 KB` | Step 28 `VAL256` 原地 + 跑动 `16 kHz` 训练演进 JSON | `181a051fac3298fd` |
| `move_suite_16khz_batch1_v5_summary.json` / `batch2` | `24 KB` | Step 26j 6 组压力测试全集（含 `shifted_ball` 与 `sim2real_69soc_friction` 噪声压测） | `5eaa4424` / `ac916e0f` |

---

## 二、整机物理标定与系统架构

### 1. 统一实测标定整机资产（`21.4696 kg`）
相较于旧版 `quadsmash_full_racket_v4_r3.usd`（`20.710 kg`），新标定资产 [Go2_Piper_measured_calibrated.usda](../experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda)（SHA256 `d1312da4cb4747a3...`）包含：
- **质量增量 `+0.760 kg`**：Go2 机身 + Orin NX 拓展坞（`7.692 kg`）、6061 铝转接盒 + 24V DC-DC 稳压板（`0.585 kg`）、四腿 + PiPER `base..link5`（`12.973 kg`）、`link6 + flange_link`（`0.047 kg`）、AXFORCE80 球拍 + 无碰撞重叠 R2 夹具（`0.173 kg`，修正了原 `flange_link ↔ Racket/Clamp` 8.5 mm 干涉并留出 `+1.0 mm` 净空）。
- **几何偏移**：`Piper/base_link` 相对旧模型后移 **`-67.0 mm X`**、抬高 **`+58.7 mm Z`**。
- **执行器与 BMS 安全契约（实机 69%-SoC 标定）**：
  - 髋/大腿力矩上限 `23.5 Nm`，常规小腿 `23.5 Nm`；
  - 起跳发力窗（`local_t ∈ [1.04, 1.21] s`）小腿解锁至 `40.5 Nm`（`push_kp = 31.8, push_kd = 0.44`），12 关节总力矩满足实机 Go2 69%-SoC BMS 红线（峰值 `≤ 288.1 Nm`，超过 `230 Nm` 最长连续持续 `≤ 30 ms`；实测 `FIXED128` 峰值 `239.8 Nm`、`>230 Nm` 仅 `10.0 ms`）。

### 2. 三段式全流程控制架构（跑动 → 助跑交接 → 4-Regime 跳扣）
1. **Phase 0：全向定位跑动（`loco_ppo_v3_sim2real`）**
   - 50 Hz 闭环步态控制器，将机器狗从初始随机偏移站位稳步移动到目标起跳准备区；训练阶段已注入减速器库仑/粘性摩擦（`0.18–0.55 Nm`）、`+1.5 kg` 负载偏置及 `65%` 动作延迟 DR。
2. **Phase 1：连续助跑过渡桥（`run_in_bridge_v4_2147kg` + Command-Based Arm Slew Fix）**
   - 在发球后以无刹车连续滑步过渡到 `j_clock = 2.00 s` 起跳交接态（`bridge_anchor_x = -0.030 m`，交接位置误差 `2.3 cm`，消除跑动到起跳的停顿抖动）。
3. **Phase 2：4-Regime 因果门控跳扣控制器（`CausalHighZGatedDualActor`）**
   - 每个专家子网络均由 **三路门控头** 组成：`actor.base`（助跑/起跳）、`actor.approach`（空中挥拍窗口 `tick 238..308`）、`actor.recovery`（击球后落地缓冲与站立恢复，配合 `AdaptCatchKd` 变阻尼落地吸收）。
   - 根据严格因果可观测来球特征自动混合四个正交专家（无任何未来特权泄露）：
     - `actor_nom`：常规中低球（`z ≤ 1.820 m, y < 0.080 m, ft > 0.720 s`）
     - `actor_lf_specialist`：左侧宽球 / 快速来球（`y ≥ 0.085 m` 或 `ft ≤ 0.715 s`, `z ≤ 1.820 m`）
     - `actor_highz_specialist`：中高空球（`1.832 ≤ z ≤ 1.849 m`）
     - `actor_ext_highz_specialist`：极高空球（`z ≥ 1.856 m`）

---

## 三、完整训练演进路线（旧 `20.71 kg` → 新 `21.47 kg` Step 28）

所有关键节点统一在 **真 `16 kHz` PhysX** 下评测（`VAL256` 为开发验证集、`FIXED128` 为严格互斥的官方门禁集）：

| 阶段 | 模型与关键改动 | `VAL256` 原地 (`REL`/`STR`) | `VAL256` 跑动 (`REL`/`STR`) | **官方 `FIXED128` 原地 (`REL`/`STR`)** | **官方 `FIXED128` 跑动 (`REL`/`STR`)** | `bg` 摔倒 / `rnet` / BMS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **旧天花板 `Step 22B (T5)`** | 旧 `20.71 kg`（3-Band，已过实机 Stage 10A/B/C） | `88.67%` / `77.73%` (`227`/`199`) | — | `79.69%` / `72.66%` (`102`/`93`) | — | `rnet=1`, `BMS 128/128` |
| `Step 25a` 零样本迁移 | 直接拿旧 `T5` 跑新 `21.47 kg` 模型 | `6.64%` / `5.47%` (`17`/`14`) | — | — | — | `bg=184/256`（完全失效） |
| `Step 25b` 直接 2 kHz RL | 在 `2 kHz` 直接端到端全身 PPO（`v3`） | `3.52%` / `1.56%` (`9`/`4`) | — | — | — | `bg=183`（2 kHz 反弹失真） |
| `Step 26a` SuperMimic 迁移 | `2 kHz` 跟踪旧 `T5` 机身 + 6-DoF 世界系拍面轨迹 | `55.47%` / `49.61%` (`142`/`127`) | — | — | — | `bg=38`, `rnet=0`, `BMS 256/256` |
| `Step 26b` 16 kHz 全链 PPO | 真 `16 kHz` 全身端到端微调 | `60.55%` / `57.81%` (`155`/`148`) | — | — | — | `bg=26`, `rnet=0`, `BMS 256/256` |
| `Step 26c1` 16 kHz 挥拍头 | 单网络冻结 `base/rec`，解耦精调 `approach` | `67.58%` / `62.89%` (`173`/`161`) | — | — | — | `bg=29`, `PA 114/106`, `PB 59/55` |
| `Step 26g1 → 26i` 4-Regime | 升级 4 专家 SuperMimic + `512 env` 真 `16 kHz` 纯 `approach` | `81.25%` / `75.00%` (`208`/`192`) | — | — | — | `bg=15`, `qstr=247`, `rnet=0` |
| `Step 26j` 纯恢复强化 | 冻结起跳/挥拍，4 专家纯 `recovery` 强化 | `78.12%` / `73.44%` (`200`/`188`) | `80.08%` / `74.22%` (`205`/`190`) | **`80.47%` / `75.00%`** (`103`/`96`) | `77.34%` / `73.44%` (`99`/`94`) | `bg=10/11`, `rnet=0`, `BMS 128/128` |
| `Step 27b/27d` 跑动恢复强化 | 混入跑动交接初始状态，强化 4 专家纯 `recovery` | `79.30%` / `73.83%` (`203`/`189`) | `80.86%` / `74.61%` (`207`/`191`) | **`83.59%` / `77.34%`** (`107`/`99`) | **`80.47%` / `75.78%`** (`103`/`97`) | `bg=6/7`, `rnet=0`, `BMS 128/128` |
| **`Step 28` 最终冠军 (`iter15`)** | **100% 冻结 `base/rec`，1/3 原地 + 1/3 干净跑动 + 1/3 扰动跑动联合纯 `approach` 真 `16 kHz` PPO** | **`83.59%` / `81.25%`** (`214`/`208`) | **`88.28%` / `84.77%`** (`226`/`217`) | **`84.38%` / `78.91%`** (`108`/`101`) | **`82.81%` / `78.12%`** (`106`/`100`) | **`bg=4/5`, `rnet=0`, `BMS 128/128`** |

---

## 四、最新冠军（`Step 28`）详细拆解与全工况压力测试

### 1. 官方 `FIXED128`（真 `16 kHz`，Nominal / Clean 口径）明细
来源：[step28_it15_official_fixed128_native_metrics.json](../experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step28_it15_official_fixed128_native_metrics.json) & [step28_it15_official_fixed128_move_suite_summary.json](../experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step28_it15_official_fixed128_move_suite_summary.json)

| 场景（每组 `128` 球，`64 PA + 64 PB`） | 跑动到达（摔倒） | `REL_c5` | `STR_c5` | Panel A (`REL`/`STR`) | Panel B (`REL`/`STR`) | `qstr` 触弦 | `rec` 恢复 | `bg` 摔倒 | `rnet` 触网 | `bnet`/`loob`/`woob` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **原地起跳（Native `FIXED128`）** | — | **`84.38%` (`108`)** | **`78.91%` (`101`)** | **`58` / `58`** (`90.6%`) | **`50` / `43`** (`78.1%`) | `124` | `120` / `119` | **`4` (`3.1%`)** | **`0`** | `5` / `8` / `6` |
| **标准跑动接管（`0.60 m` 助跑）** | `128/128` (`0`) | **`82.81%` (`106`)** | **`78.12%` (`100`)** | **`59` / `58`** (`92.2%`) | `47` / `42` (`73.4%`) | `124` | `117` / `117` | **`5` (`3.9%`)** | **`0`** | `6` / `11` / `1` |
| **小范围随机站位跑动（最远 `1.24 m`）** | `127/128` (`0`) | **`82.81%` (`106`)** | **`82.03%` (`105`)** | `56` / `56` (`87.5%`) | **`50` / `49`** (`78.1%`) | `123` | `114` / `113` | `8` (`6.3%`) | **`0`** | `5` / `9` / `2` |
| **外部扰动压力（`perturbation_stress`）** | `126/128` (`0`) | **`80.47%` (`103`)** | **`79.69%` (`102`)** | `57` / `57` (`89.1%`) | `46` / `45` (`71.9%`) | `124` | `114` / `114` | `7` (`5.5%`) | `1` | `6` / `8` / `2` |

- **遥测与安全（Native `FIXED128`）**：中位起跳最高机身 `z = 0.704 m`、拍心 `z = 1.827 m`；12 腿总力矩峰值 `239.8 Nm`（`p95 = 225.5 Nm`），超过 `230 Nm` 最长连续仅 `10.0 ms`，**`128/128` 严格通过 69%-SoC BMS 安全门禁**；机械臂峰值力矩比已从 `Step 26c1` 的 `10.2×` 降至 **`4.96×`**（仍高于实机额定值，见第六节）。
- **`VAL256` 跑动分域命中（Step 28 `iter15`）**：`nom = 112/124 (90.3%)`、`mid_hz = 39/40 (97.5%)`、`ext_hz = 31/34 (91.2%)`、`lf_fast = 29/37 (78.4%)`、`lf_left = 15/21 (71.4%)`。

### 2. 极端偏移与 Sim2Real 噪声压力测试（`Step 26j` + Bridge v5，透明公开短板）
来源：[move_suite_16khz_batch1_v5_summary.json](../experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/move_suite_16khz_batch1_v5_summary.json) & [move_suite_16khz_batch2_v5_summary.json](../experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/move_suite_16khz_batch2_v5_summary.json)

| 极端压力场景（`128` 球） | 跑动到达 | `REL_c5` | `STR_c5` | `qstr` | `bg` 摔倒 | 根因诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 极高球助跑留量（`extreme_highz_takeoff_margin`） | `127/128` | `74.22%` (`95`) | `65.62%` (`84`) | `124` | `18` | 表现稳健（Step 28 尚未补跑该项） |
| **球+人同步大偏移（`shifted_ball_and_robot`）** | `127/128` | **`44.53%` (`57`)** | **`43.75%` (`56`)** | `120` | `16` | 球偏移 `dx∈[-0.3,0], dy∈[-0.5,+0.5]` 时下网激增（`bnet=44`） |
| **Sim2Real 传感器噪声 + 摩擦（`sim2real_69soc_friction`）** | **`128/128`** | **`19.53%` (`25`)** | **`17.19%` (`22`)** | **`55`** | **`39`** | 前置 `loco+bridge` 100% 到达，但跳扣主体全程无观测噪训练，遇 IMU/编码器/球噪后大量漏击摔倒 |

---

## 五、评测集设置与口径透明声明

| 测试集 | 球数与构成 | 物理与重置噪声 | 统计角色 |
| :--- | :--- | :--- | :--- |
| **`VAL256`** (`val256_strict.spec.json`) | `256` 球（`128 PA + 128 PB`） | 真 `16 kHz`、**零初始噪声 / 零观测噪声（Clean）** | 开发验证集（训练期调参选模型） |
| **`FIXED128`** (`fixed128.json.gz`, SHA256 锁定) | `128` 球（`64 PA + 64 PB`） | 真 `16 kHz`、**零初始噪声 / 零观测噪声（Clean）** | 官方版本门禁集（与训练/VAL 严格互斥） |
| **`INDEPENDENT512`** (`independent512.json.gz`, SHA256 锁定) | `512` 球（`256 PA + 256 PB`） | 真 `16 kHz`、**零初始噪声 / 零观测噪声（Clean）** | 终极盲测集（**尚未在 `21.47 kg` 上评测，留作终审一次盲测**） |

- **Panel A vs Panel B**：拦截面固定 `x = 1.10 m`；Panel A 为标准舒适区（`y ∈ [-0.10, +0.10] m, z ∈ [1.76, 1.84] m, t ∈ [0.69, 0.81] s`），Panel B 为宽域困难区（`y ∈ [-0.20, +0.20] m, z ∈ [1.70, 1.90] m, t ∈ [0.64, 0.86] s`）。
- **`STR_c5` vs `REL_c5`**：两者均要求腾空合法触弦、零触网犯规且球落入 **`2 m × 2 m` 精准目标框（`x ∈ [2.0, 4.0] m, |y| ≤ 1.0 m`）**；`STR_c5` 要求向下向前扣压、`v_out ≥ 5.0 m/s`、落地稳站 `0.80 s`（`≤ 15°`、`≤ 0.3 m/s`），`REL_c5` 要求向前、`v_out ≥ 4.5 m/s`、落地稳站 `0.40 s`（`≤ 25°`、`≤ 0.5 m/s`）。
- **无噪训练与评测声明**：前置 `loco_ppo_v3_sim2real` 与 `run_in_bridge` 在训练时包含减速器摩擦/动作延迟 DR；**跳扣主体（`Step 26a–28`）训练时仅在 `Step 27b/28` 加入了小范围初始站位随机化，尚未注入实时传感器观测噪声与质量/摩擦 DR**。

---

## 六、已知局限性与下一步路线

1. **首要攻关：跳扣主体 Sim2Real 观测噪声 + 物理 DR 微调**
   - 以 `step28_it15_move_pb_champion.pt` 为起点，在训练期注入 IMU/关节编码器/动捕球位噪声、1 帧动作延迟与 `±1 kg` 质量/地面摩擦 DR，目标将 `sim2real_69soc_friction_f128` 从 `19.5%` 拉回 `65%–75%+`。
2. **机械臂实机力矩限幅收敛**
   - 将 `peak_piper_tau_ratio` 从当前的 `4.96×` 进一步约束至真实 PiPER 额定执行器边界（`(30, 32, 25, 12, 12, 8) Nm`）以内。
3. **大范围球+人同步偏移（`shifted_ball_and_robot`）下网修正**
   - 针对 `bnet = 44` 优化跨位姿交接后的起跳/挥拍仰角补偿。
4. **终审盲测与全系统联调**
   - 在 Sim2Real 强化版定型后，一次性评测冻结盲测集 **`INDEPENDENT512`**（真 `16 kHz`），并与普通击球策略（`eth_normal_hit`, `champion_physx_v2`）在 `16 kHz` PhysX 下做高低球切换连续多回合联调。

---

## 七、一键复验命令（本机 Isaac Lab `16 kHz`）

```bash
# 1. 官方 FIXED128 原地起跳 16 kHz 门禁复验（Step 28 总冠军）
/home/autodrive/Isaac/env_isaaclab/bin/python \
  experiments/E2_clean_move_highjump_c5/step10d_eval_official_fixed128_t2.py \
  --headless \
  --policy-ckpt experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt \
  --robot-usd measured_calibrated \
  --output /tmp/verify_step28_fixed128_native

# 2. 官方 FIXED128 跑动接管三套件 16 kHz 复验（Bridge v4 + arm slew fix）
/home/autodrive/Isaac/env_isaaclab/bin/python \
  experiments/E2_clean_move_highjump_c5/step18b_eval_directed_jump_move_suite_16khz.py \
  --headless \
  --policy-ckpt experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt \
  --locomotion-ckpt experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/loco_ppo_v3_sim2real.pt \
  --run-in-bridge-ckpt experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/run_in_bridge_v4_2147kg.pt \
  --bridge-anchor-x -0.030 \
  --robot-usd measured_calibrated \
  --benchmarks official_fixed128_directed_jump small_range_robot_f128 perturbation_stress_f128 \
  --output /tmp/verify_step28_fixed128_move
```
