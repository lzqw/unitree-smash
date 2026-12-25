# RealMatchSmash128 · Exp. 2 (New) — Common-Target Controlled Comparison: Grounded Whole-Body Hit vs. Ours (Jump-Smash)

> **核心设计**：沿用 [EXP2_new](file:///home/autodrive/LZQW/EXP-paper/EXP2_new) 严格共目标区对照协议，迁移至全新 4 原型真实比赛发球基准 **`RealMatchSmash128`**（`defensive_net_lift`、`mid_court_half_clear`、`rear_attack_clear`、`short_flick_serve`）。在独立验证集 `RealMatchVal128`（`seed = 20269999`）上完成双策略标定并冻结两个不重叠、等尺寸共同目标区（Panel A / Panel B），再在完全留出的 `RealMatchSmash128`（`seed = 20261225`）上开展精确 `16 kHz` PhysX 同球同起点的配对评测。

## 1. 统一实验契约（`frozen_protocol.json`）
- **物理引擎与真羽毛球动力学**：精确 `16 kHz` PhysX（$dt = 62.50\,\mu\mathrm{s}$），真羽毛球二次气动阻力 $L = 4.1\text{ m}$（$k = 0.243902\text{ m}^{-1}$，$m = 5.2\text{ g}$，Jump-Smash 与 Grounded 运行期自由落体实测均精确验证为 $k_{\mathrm{meas}} = 0.24390\text{ m}^{-1}$）。
- **机器人、球网与实机硬件约束**：统一 `21.485 kg` Go2 EDU + AgileX PiPER + AXFORCE80 64 线床球拍、严格实机执行器速度/力矩上限（`--real-hw-caps`：`ht_vel = 30.1 rad/s`，`calf_vel = 15.7 rad/s`，PiPER 关节上限）、`1.524 m` 球网（$x = 1.50\text{ m}$）、统一世界坐标初始站位（Zones A+B+C1：`r ∈ [0, 0.08) / [0.08, 0.20) / [0.20, 0.30] m`，由 Jump-Smash Panel A 导出 `start_xy_m` 供 Grounded 按 `trial_global_idx` 逐比特复现）、统一 `10 ms` 流式观测延迟 + 因果捕获窗口、统一 Go2 69% SoC BMS 保护（全部 `1,536/1,536 = 100.0%` BMS 安全；Grounded 击球腾空 `0/384` & `0/382`）。
- **独立验证集 `RealMatchVal128` 标定并冻结的两个共同目标区（均 `0.60 m × 1.20 m`，关于中线 $y = 0$ 对称）**：
  - **Panel A（前中场目标区）**：$d_{\mathrm{land}} \in [1.30, 1.90]\text{ m},\ |y| \le 0.60\text{ m}$（$x \in [2.80, 3.40]\text{ m}$）；
    - Ours — Jump-Smash：`Step 32D`（`pitch_shift = -0.08 rad`，`yaw_bias = 0.00 rad`）
    - Grounded Whole-Body Hit：`eth_normal_hit_real_L41_champion.pt`（`aim_x = 3.50 m`，`z_sweet = 1.25 m`，`net_margin = 0.30 m`）
  - **Panel B（中场目标区）**：$d_{\mathrm{land}} \in [1.90, 2.50]\text{ m},\ |y| \le 0.60\text{ m}$（$x \in [3.40, 4.00]\text{ m}$）；
    - Ours — Jump-Smash：`Step 32D`（`pitch_shift = 0.00 rad`，`yaw_bias = -0.10 rad`）
    - Grounded Whole-Body Hit：`champion_physx_real_L41.pt`（`aim_x = 4.50 m`，`z_sweet = 1.25 m`，`net_margin = 0.30 m`）
- **统一时间与指标定义**：
  - 来球至出球：$T_{\mathrm{pre}} = t_{\mathrm{release}} - t_{\mathrm{launch}}$（发球 $t=0$ 至球拍–球分离）；
  - 出射角 $\theta_{\mathrm{out}}$（°，描述性几何指标，不设加粗方向）与出球速度 $v_{\mathrm{out}}$（m/s ↑）；
  - 来球至落地：$T_{\mathrm{total}} = t_{\mathrm{first\ landing}} - t_{\mathrm{launch}} = T_{\mathrm{pre}} + T_{\mathrm{flight}}$（核心总压迫时间 ↓）。

## 2. 留出测试集 `RealMatchSmash128` 配对主表（每目标区 $N = 384$，总计 `1,536` 局）

| Target Evaluation | Method | Panel A $T_{\mathrm{pre}}$ (ms) ↓ | Panel A $\theta_{\mathrm{out}}$ (°) | Panel A $v_{\mathrm{out}}$ (m/s) ↑ | Panel A $T_{\mathrm{total}}$ (ms) ↓ | Panel B $T_{\mathrm{pre}}$ (ms) ↓ | Panel B $\theta_{\mathrm{out}}$ (°) | Panel B $v_{\mathrm{out}}$ (m/s) ↑ | Panel B $T_{\mathrm{total}}$ (ms) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paired Common-Target** ($n_{\mathrm{paired}}$: 101 / 50) | Grounded Whole-Body Hit | 1289.2 ± 45.9 | +43.2 ± 3.9 | 5.90 ± 0.33 | 2310.2 ± 69.1 | 1320.0 ± 43.9 | +34.7 ± 4.8 | 6.91 ± 0.43 | 2307.0 ± 80.1 |
| | **Ours — Jump-Smash** | **1162.9 ± 51.1** | −9.4 ± 2.1 | **6.67 ± 0.37** | **1767.6 ± 47.8** | **1181.6 ± 49.0** | −6.8 ± 2.9 | **7.61 ± 0.35** | **1815.5 ± 50.9** |
| **All In-Target Returns** ($N = 384$ per region) | Grounded Whole-Body Hit | 1293.5 ± 44.7 | +43.5 ± 4.0 | 5.90 ± 0.36 | 2316.6 ± 71.0 | 1310.1 ± 46.8 | +35.1 ± 5.3 | 6.95 ± 0.43 | 2303.5 ± 88.3 |
| | **Ours — Jump-Smash** | **1167.5 ± 51.9** | −9.5 ± 2.0 | **6.69 ± 0.38** | **1771.4 ± 47.1** | **1170.5 ± 51.6** | −6.9 ± 2.9 | **7.58 ± 0.35** | **1802.8 ± 53.3** |

## 3. 核心结论与配对混杂审计
- **最高触球高度（图一直接标注于触球点旁）**：Ours — Jump-Smash 最高触球高度 **`1.92 m`**（均值 `1.87 m`，高出 `1.524 m` 球网 `+0.40 m`） vs. Grounded Whole-Body Hit 最高触球高度 **`1.30 m`**（均值 `1.22 m`，低于球网 `-0.23 m`），同时跳扣离网更近 `-23.5 ~ -25.6 cm`。
- **Panel A（$n_{\mathrm{paired}} = 101$，82 条独立来球）**：
  - 提前 **`126.2 ms`** 截球出拍（$T_{\mathrm{pre}}$，$p = 2.66 \times 10^{-18}$），出射角由 `+43.2°` 翻转至 `−9.4°`（`-52.6°`），出球速度提升 `+0.76 m/s`（`+13.0%`，$p = 2.23 \times 10^{-17}$），来球至落地总耗时 $T_{\mathrm{total}}$ 压缩 **`542.6 ms`**（击球后飞行 $T_{\mathrm{flight}}$ 压缩 **`416.4 ms`**，$p = 2.66 \times 10^{-18}$；按独立来球聚类 Wilcoxon $p = 3.66 \times 10^{-15}$）。
  - **落点深度混杂审计**：Jump-Smash 在 Panel A 配对中平均落点反而更深 **`+13.3 cm`**（`1.754` vs. `1.621 m`），其中 `81/101` 局跳扣落点严格更深（均深 `+18.7 cm`），依然保持 **`100.0%` 更快**（总耗时快 **`-537.5 ms`**，飞行快 **`-412.0 ms`**）；在 $|\Delta d_{\mathrm{land}}| \le 15\text{ cm}$ 严格等距子集（$n = 53$）上总耗时快 **`-548.1 ms`**（`100.0%` 更快）。
- **Panel B（$n_{\mathrm{paired}} = 50$，43 条独立来球；跳扣命中目标区 `197/384 = 51.3%` vs. 站打 `101/384 = 26.3%`）**：
  - 提前 **`138.4 ms`** 截球出拍（$T_{\mathrm{pre}}$，$p = 1.78 \times 10^{-15}$），出射角由 `+34.7°` 翻转至 `−6.8°`（`-41.6°`），出球速度提升 `+0.70 m/s`（`+10.1%`，$p = 8.01 \times 10^{-10}$），来球至落地总耗时 $T_{\mathrm{total}}$ 压缩 **`491.5 ms`**（$T_{\mathrm{flight}}$ 压缩 **`353.1 ms`**，$p = 1.78 \times 10^{-15}$；按独立来球聚类 Wilcoxon $p = 2.27 \times 10^{-13}$）。
  - **落点深度混杂审计**：配对平均落距仅差 **`-3.0 cm`**（`2.144` vs. `2.174 m`，$p = 0.287$ 无显著差异，$KS = 0.14$）；严格等距子集（$|\Delta d| \le 15\text{ cm}$，$n = 23$，落距差 `-0.15 cm`）总耗时快 **`-486.8 ms`**（`100.0%` 更快）；在 Jump-Smash 落点更深的 `21` 局（均深 `+17.3 cm`）上仍 **`100.0%` 更快**（`-449.5 ms`）。

## 4. 文件清单
- **论文主表**：[table_exp2_new_common_target.tex](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/table_exp2_new_common_target.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/table_exp2_new_common_target.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/table_exp2_new_common_target.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/exp2_new_table.csv)
- **图一（来球到回球完整轨迹 + 触球点旁直接标注双方最高触球高度 `1.92 m` / `1.30 m`）**：[fig1_exp2_new_full_trajectory.png](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig1_exp2_new_full_trajectory.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig1_exp2_new_full_trajectory.pdf)
- **图二（$\theta_{\mathrm{out}}$ vs. $v_{\mathrm{out}}$ 散点图，圆圈=普通击球 / 三角=跳扣，颜色深浅=$T_{\mathrm{total}}$）**：[fig2_exp2_new_theta_v_total_scatter.png](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig2_exp2_new_theta_v_total_scatter.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig2_exp2_new_theta_v_total_scatter.pdf)
- **配套分析图（3-Panel 落点分布 & 配对落距审计）**：[fig_exp2_new_common_target_3panel.png](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig_exp2_new_common_target_3panel.png) · [fig_exp2_new_paired_audit.png](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/fig_exp2_new_paired_audit.png)
- **协议、统计与脚本**：[frozen_protocol.json](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/frozen_protocol.json) · [exp2_new_audit_and_stats.json](file:///home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/exp2_new_audit_and_stats.json) · `scripts/` · `data/` · `val128_calibration/`
