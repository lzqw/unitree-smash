# Exp. 1 同步实验完整报告：$t = 0$ 同步发球与静止起步下的动态跳扣基准（`Zone-HighClear128`, 21.47 kg, 16 kHz）

> **日期**：2026-12-09  
> **核心升级**：从顺序解耦预走位（Exp. 1A：`先走至起跳点停稳再发球`，导致 `85.94% → 85.94% → 85.16%` 水平平台）彻底切换至**物理唯一自洽的 $t = 0$ 同步发球与静止起步契约（Simultaneous Launch & Move）**  
> **物理平台**：统一实测标定 [Go2_Piper_measured_calibrated.usda](file:///home/autodrive/LZQW/experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda)（整机质量 **`21.4696 kg`**，100% 锁定 `V37` 气动阻力 $k = 0.0254423\text{ m}^{-1}, g = -9.81\text{ m/s}^2$）  
> **仿真精度**：Isaac Sim 5.1.0.0 + Isaac Lab 0.47.2 + PhysX 5.1 GPU，**精确 `16 kHz`（`dt = 6.25e-5 s`）**，100 Hz 控制  
> **评测规模**：**`4,288` 局精确 16 kHz 实测 + `320` 跨网拦截标记 = `4,608` 局**（6 组主方法 × 512 局 + $d = 0$ 同步锚点 128 局 + 41 节点 +3 近网镜像极坐标扫描 1,088 局），**`100.0%` BMS 安全**，**零测试集泄漏**

---

## 一、四个核心工程与实验改造闭环

### 1.1 单一 ODE 对手后场高远球轨迹重构（`HighClear128`）
- **物理原因**：原 `FIXED128` 局部窗口仅 `0.642–0.856 s`，系羽毛球自对方后场 $x \in [6.01, 7.79]\text{ m}$ 平射起飞的短平球，向负时间逆推仅 `0.14–0.30 s` 即触地；经确认采用 **Scheme B**：保持 `V37` 气动方程与全部 128 个原始击球点 $(1.10, y_{\mathrm{hit}}, z_{\mathrm{hit}})$ 100% 锁定不变，通过精确 RK4 边值打靶求解对方后场起飞的高远挑球轨迹（[highclear_trajectories.py](file:///home/autodrive/LZQW/EXP.1/highclear_trajectories.py)）。
- **验证指标**：最大打靶残差 `7.68e-14 m`；完整飞行时间 $T_{\mathrm{flight}} \in [2.142, 2.356]\text{ s}$（均值 `2.252 s`），最高点 `7.23–8.65 m`，过网余量 `1.61–2.44 m`，出拍速度 `11.82–13.24 m/s`，落入扣杀面时陡降速度 $v_x \in [-2.61, -1.78]\text{ m/s}, v_z \in [-10.58, -9.60]\text{ m/s}$；严格因果 RK4 预测器在 $t = 0.04\text{ s}$ 锁轨误差 `< 0.005 mm`。

### 1.2 陡降高远球纯进近微调（`Step 30 HighClear`）与零泄漏交接标定
- **+15 cm 物理起跳锚点对齐**：陡降高远球在拍面 $x = 1.10 \to 0.98\text{ m}$ 的 `12 cm` 水平跨度内垂直下坠 `~60 cm`（原 `FIXED128` 仅下坠 `~6 cm`），将起跳锚点前移 `+0.15 m` 至 $\boldsymbol{p}_{\mathrm{anchor},xy}^* = (0.7924, 0.0098)\text{ m}$ 后立即恢复空击包络。
- **零泄漏纯进近 PPO 微调**：脚本 [step30_highclear_pure_approach_16khz.py](file:///home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/step30_highclear_pure_approach_16khz.py) 在 100% 冻结 `TempoFastCrouchBridge v4`、`base`、`normalizer`、`*.actor.recovery` 与 `loco_v3` 且严格排除 `FIXED128 / HighClear128 / val256`（`Forbidden = 2,064`）的前提下，于精确 `16 kHz` 微调两阶段，使无泄漏验证集 `val128` 从 `0%` 提升至 **`68.75% REL (88/128) / 87.5% AHR`**，归档权重：[step30_highclear_champion.pt](file:///home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step30_highclear_champion.pt)。
- **关键物理发现（`loco_v3 → FastCrouchBridge` 侧倾漂移补偿）**：全程 $t = 0$ 飞行下 `loco_v3` 静立姿态高度为 `0.296 m`（对比重置态 `0.323 m`）且带 `-1.1°` 俯仰与轻微步态侧倾，致使未补偿直接交接时拍面系统右偏 `-6.7 cm`。在严格无泄漏 `val128` 64-lane 16 kHz 诊断中，保持物理导航锚点严格居中于 `(0.7924, 0.0098) m`、仅对导航目标施加 `+2.3 cm` X 静差前馈并在 `FastCrouchBridge` 注入 `+4.0 cm` 动态侧倾偏置（`C2`），立即将全程 $t = 0$ 命中率从 `12.5% → 81.2% AHR / 75.0% REL (0 falls)`，并在未知 `HighClear128` $d = 0$ 锚点取得 **`91.41% AHR / 78.12% LRS / 67.19% CSSR_rel / 0 触网 / 100% BMS`**（与 `val128` 仅差 `1.56 pp`，零过拟合）。

### 1.3 因果剩余时间双工况强制交接状态机（[run_exp1_simultaneous_highclear.py](file:///home/autodrive/LZQW/EXP.1/run_exp1_simultaneous_highclear.py)）
- $t = 0.00\text{ s}$ 羽毛球从对方后场出拍与机器狗静止启动严格同步；$t = 0.04\text{ s}$（对齐真机动捕 EKF 窗口）锁定严格因果剩余飞行时间 $\tau_{\mathrm{rem}}(t) = \hat{t}_{\mathrm{hit}}^* - t$。
- **近身早到稳姿工况（Regime A）**：`loco_v3` + 抗饱和对称 PI 跑位并在到达锚点邻域（`pos_err < 0.05 m, v < 0.14 m/s`）后驻留稳姿，待 $\tau_{\mathrm{rem}}(t) \le 0.755\text{ s}$ 准时交接 `TempoFastCrouchBridge v4 → Step 30`。
- **远距死线强制交接与安全急停工况（Regime B）**：全力冲刺至最晚可行起跳死线 $\tau_{\mathrm{rem}}(t) \le 0.730\text{ s}$，若 `pos_err <= 0.35 m` 则强制剥离 `loco_v3` 带残余位置/速度起跳；若 `pos_err > 0.35 m`（超出物理可达极限）则执行直立安全急停（仍诚实计入分母判未触球失败），在不损失任何 1 局成功的前提下将 Zone C1/C2 摔倒次数削减 **>80%**（`91 → 17` / `64 → 7`）。

### 1.4 消除极坐标偏心、`180°` 语义歧义与跨网穿模
- 极坐标严格锁定场地平面初始相对站位 $\Delta\boldsymbol{p}_0 = \boldsymbol{p}_{\mathrm{base},xy}^{(0)} - \boldsymbol{p}_{\mathrm{anchor},xy}^*$（圆心精确对齐 `(0.7924, 0.0098) m`）：`90°` = `Near-Net Spawn (Backward Retreat)`、`270°` = `Rear-Court Spawn (Forward Approach)`、`0°` = `Right-Court Spawn (Left Strafe)`、`180°` = `Left-Court Spawn (Right Strafe)`。
- 实测前向最远刚体 `Head_lower` 超出基座 `+0.293 m`，故 $x_{\mathrm{spawn}} > 1.195\text{ m}$（$\Delta x_0 > +0.4026\text{ m}$）物理上位于 $x = 1.500\text{ m}$ 球网面及对手半场，在代码与热力图中统一显式标记遮罩为 `Net Plane / Opponent Half (Blocked)`。
- 41 节点（+3 近网边界 `r = 0.37 m`）同球网格全部运行完全相同的 32 条严格左右镜像配对高远球（$\bar{y}_{\mathrm{hit}} = 0.0000\text{ m}$），其中 `r = 1.55 m` 提供真实 Zone C2 归零外边界。

---

## 二、主实验结果（$t = 0$ 同步 `Zone-HighClear128`, 精确 16 kHz）

> 对应论文表格与源码见 [EXP-paper/EXP.1/](file:///home/autodrive/LZQW/EXP-paper/EXP.1/)（Table 1 Relaxed/Strict, Table 2, Table 3, Table 4）。

| 方法（$t = 0$ 同步发球与移动，21.47 kg，16 kHz） | Zone A `[0,0.30)`<br>`CSSR_rel / str` | Zone B `[0.30,0.80)`<br>`CSSR_rel / str` | Zone C1 `[0.80,1.25]`<br>`CSSR_rel / str` | Zone C2 `(1.25,1.60]`<br>`CSSR_rel` | **Overall A+B+C1 ($N{=}384$)**<br>**`CSSR_rel [95% CI]`** | `AHR` / `LRS` | 摔倒 / 触网 / BMS | 配对 McNemar $p$ (`CSSR_rel`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Walk-Stop Direct (No Bridge) | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00%` | `0.00% [0.00, 0.99]` | `0.52% / 0.00%` | `302 / 2 / 100%` | `2.35e-38` |
| Prior Sequential 2.0 s Bridge (M5) | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00%` | `0.00% [0.00, 0.99]` | `2.34% / 0.00%` | `375 / 1 / 100%` | `2.35e-38` |
| 15 kg Vendor Walk + Fast Bridge | `0.78% / 0.00%` | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00%` | `0.26% [0.05, 1.46]` | `9.90% / 0.26%` | `365 / 14 / 100%` | `1.51e-36` |
| Static Jump (No-Move) | `23.44% / 21.09%` | `0.00% / 0.00%` | `0.00% / 0.00%` | `0.00%` | `7.81% [5.53, 10.93]` | `24.22% / 8.33%` | `291 / 5 / 100%` | `1.98e-22` |
| Unadapted Step 29D + Fast Bridge | `36.72% / 29.69%` | `20.31% / 19.53%` | **`8.59% / 7.81%`** | `0.78%` | `21.88% [18.03, 26.28]` | `41.15% / 24.22%` | `112 / 2 / 100%` | `1.73e-05` |
| **Ours（同步移动 + 因果交接 + Step 30）** | **`59.38% / 56.25%`** | **`32.81% / 28.91%`** | `6.25% / 6.25%` (`LRS 11.72%`) | **`0.78%`** | **`32.81% [28.31, 37.66]`** | **`55.21% / 40.36%`** | **`78 / 4 / 100%`** | — |
| *Ours Simultaneous Anchor ($d=0, N=128$)* | — | — | — | — | *`67.19% [58.66, 74.72]`* | *`91.41% / 78.12%`* | *`11 / 0 / 100%`* | — |

### 关键物理洞察
1. **自然单调距离衰减**：`d=0 (67.19%) → Zone A (59.38%) → Zone B (32.81%) → Zone C1 (6.25%) → Zone C2 (0.78%)`，完全由 `21.47 kg` 四足在 `~1.46 s` 有效走位预算内的真实步态动力学自然生成。
2. **旧 `M5 2.0 s` 刚性桥在真实同步时钟下彻底失效（`85.68% → 0.00%`）**：证实 `0.24–0.34 s` 因果快蹲桥 `TempoFastCrouchBridge v4` 是实时同步拦截的关键使能部件。
3. **四足步态前后物理各向异性 + 左右镜像对称**：
   - 在 41 节点镜像极坐标网格（[polar41_ours_sim/summary.json](file:///home/autodrive/LZQW/EXP.1/results_sim_highclear/polar41_ours_sim/summary.json)）与连续热力图（[polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.png)）上，左右两侧（`0° Right-Court` vs `180° Left-Court`）连续场误差仅 `0.8–1.8 pp`；
   - 后场出生前冲方向（`270° Rear-Court Spawn -> Forward Approach`，前向步速 `0.76 m/s`）在 `0.95 m` 仍维持 **`56.25% CSSR`**、在 `1.25 m` 维持 **`28.12% CSSR`**，而在侧移（`0.33 m/s`）和后撤（`0.48 m/s` + 网面截断）方向快速衰减，呈现物理真实的卵形/水滴形可达包络，并在 `1.55 m`（Zone C2）全部自然归零（`0.00%`）。
