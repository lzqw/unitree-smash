# Exp. 2 — Tactical Advantage of Jump-Smash vs. Ground Hit & Spatiotemporal Reachability Envelope

> **评测契约**：在完全相同的留出测试集 **`Zone-HighClear128`** 来球轨迹（$t = 0$ 同步发球与静止起步、统一标定 `21.4696 kg` Go2+PiPER、精确 `16 kHz` PhysX `dt = 6.25e-5 s`、64 线床 AXFORCE80 + `1.524 m` 规则球网、锁定 `V37` 阻力 $k = 0.0254423\text{ m}^{-1}$）上，对 **Ours (`Jump-Smash, Step 31V`)** 与 **Ground Hit (`eth_normal_hit` 冠军权重 `champion_physx_v2.pt`)** 进行严格配对对比与时空可达性扫参。  
> **总计精确 `16 kHz` 实测规模**：**`4,992` 局**（主对比 3 组 × 640 局 = `1,920` 局 + 时空可达性扫参 `Jump-Smash 1,792` 局 + `Ground Hit 1,280` 局），**`4,992 / 4,992`（`100.00%`）Go2 69% SoC BMS 安全**。  
> **实验代码路径**：[/home/autodrive/LZQW/EXP2/](file:///home/autodrive/LZQW/EXP2/)  
> **数据与图表路径**：[/home/autodrive/LZQW/EXP-paper/EXP.2/](file:///home/autodrive/LZQW/EXP-paper/EXP.2/)

---

## 一、核心实验结论（Table 2 主对比，$N = 384$ A+B+C1 & $N = 128$ $d=0$）

| 方法 / 分区 | HR↑ (%) | LRS↑ (%) | $z_{\mathrm{hit}}$↑ (m) | $t_{\mathrm{int}}$↓ (s) | $\theta_{\mathrm{out}}$↓ (°) | $v_{\mathrm{out}}$↑ (m/s) | $d_{\mathrm{land}}$↓ (m) | $T_{\mathrm{opp}}$↓ (s) | **DSR↑ (%)** | **95% CI** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall A+B+C1 ($N = 384$)** | | | | | | | | | | |
| Ground Hit (`eth_normal_hit`, Nominal $z^*\approx1.05\text{ m}$) | 93.49 | 81.25 | 1.06±0.02 | 1.878±0.047 | +49.4±3.5 | **8.09±0.27** | 5.48±0.40 | 1.232±0.055 | 0.00 | [0.00, 0.99] |
| Ground Hit (`eth_normal_hit`, Front-Drop $z^*\approx1.22\text{ m}$) | 93.23 | **93.23** | 1.23±0.02 | 1.859±0.047 | +51.3±3.5 | 7.41±0.31 | 4.91±0.39 | 1.198±0.059 | 0.00 | [0.00, 0.99] |
| **Ours (`Jump-Smash, Step 31V`, $z^*\in[1.70, 1.90]\text{ m}$)** | **96.35** | 84.90 | **1.86±0.03** | **1.786±0.050** | **-29.3±5.2** | 7.99±0.72 | **1.95±0.30** | **0.287±0.032** | **84.90** | **[80.97, 88.13]** |
| **Zone A (`[0, 0.06) m`, $N = 128$)** | | | | | | | | | | |
| Ground Hit (Front-Drop) | **100.00** | **100.00** | 1.23±0.02 | 1.858±0.047 | +51.6±3.2 | 7.42±0.29 | 4.91±0.37 | 1.203±0.052 | 0.00 | [0.00, 2.91] |
| **Ours (Jump-Smash)** | 96.88 | 89.84 | **1.86±0.03** | **1.786±0.050** | **-29.2±4.8** | **8.01±0.71** | **1.95±0.30** | **0.287±0.033** | **89.84** | **[83.40, 93.97]** |
| **Zone B (`[0.06, 0.34) m`, $N = 128$)** | | | | | | | | | | |
| Ground Hit (Front-Drop) | **100.00** | **100.00** | 1.23±0.02 | 1.858±0.047 | +51.1±3.4 | 7.40±0.32 | 4.92±0.42 | 1.195±0.059 | 0.00 | [0.00, 2.91] |
| **Ours (Jump-Smash)** | 98.44 | 89.06 | **1.85±0.03** | **1.786±0.049** | **-29.6±4.7** | **7.95±0.73** | **1.92±0.27** | **0.284±0.030** | **89.06** | **[82.48, 93.37]** |
| **Zone C1 (`[0.34, 0.50] m`, $N = 128$)** | | | | | | | | | | |
| Ground Hit (Front-Drop) | 79.69 | **79.69** | 1.23±0.02 | 1.861±0.046 | +51.1±3.9 | 7.40±0.31 | 4.89±0.39 | 1.194±0.066 | 0.00 | [0.00, 2.91] |
| **Ours (Jump-Smash)** | **93.75** | 75.78 | **1.86±0.04** | **1.786±0.050** | **-29.1±6.0** | **8.02±0.70** | **1.99±0.33** | **0.290±0.031** | **75.78** | **[67.68, 82.38]** |
| *Anchor Reference ($d = 0, N = 128$)* | | | | | | | | | | |
| *Ground Hit Anchor (Front-Drop)* | *100.00* | *100.00* | *1.22±0.02* | *1.859±0.047* | *+51.2±3.1* | *7.39±0.29* | *4.92±0.36* | *1.195±0.057* | *0.00* | *[0.00, 2.91]* |
| *Ours Jump-Smash Anchor* | *98.44* | *93.75* | *1.86±0.03* | *1.784±0.049* | *-28.9±5.0* | *8.00±0.66* | *1.97±0.32* | *0.290±0.031* | *93.75* | *[88.15, 96.80]* |

**物理机制与严格配对检验（同来球 $N=384$，vs 最强 Ground Hit Front-Drop）**：
1. **双重高合法回球率**：两者在 Zone A/B 均实现 $>80\%$ 合法回球率（Ground Hit `100.0% / 100.0%`，Jump-Smash `89.84% / 89.06%`，全 1,920 局 `100.0%` BMS 安全）。
2. **几何铁律的硬隔离**：Ground Hit 在下游 $z_{\mathrm{hit}} = 1.23\text{ m}$（Nominal $1.06\text{ m}$）击球，低于 `1.524 m` 球网，被迫以仰角 $\theta_{\mathrm{out}} = +51.3^\circ$（$+49.4^\circ$）高挑过网，落至后场 $d_{\mathrm{land}} = 4.91\text{ m}$，对手享有 **`1.198 s`** 充裕反应时间，**`DSR = 0.00%`**。
3. **起跳扣杀解锁进攻相空间**：Jump-Smash 将击球点拔高 **`+0.63 m`**（Wilcoxon $p = 1.25\times 10^{-58}$）、提前 **`73 ms`** 截击（$p = 1.25\times 10^{-58}$）、将出球角下压 **`-80.4°`** 至 **`-29.3°`**（$p = 1.25\times 10^{-58}$）、提升出球初速 **`+0.58 m/s`**（$p = 4.53\times 10^{-29}$）、收短落点 **`-2.96 m`**（$p = 1.47\times 10^{-53}$）、将对手反应时间压低 **`4.2×`**（`1.198 s → 0.287 s`，$-0.910\text{ s}$，$p = 1.47\times 10^{-53}$），将 `DSR` 从 `0.00%` 推升至 **`84.90% [80.97, 88.13]`**（精确配对 McNemar $p = 1.46\times 10^{-98}$）。

---

## 二、论文表格与可视化图表清单

1. **论文主表（与 Table 1 同构 `booktabs` 视觉风格）**：
   - [table_exp2_tactical_comparison.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.2/table_exp2_tactical_comparison.tex) · [PNG (300 DPI)](file:///home/autodrive/LZQW/EXP-paper/EXP.2/table_exp2_tactical_comparison.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.2/table_exp2_tactical_comparison.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.2/exp2_tactical_comparison.csv)
2. **实验二核心结果散点图（对应图 1 右半幅时空包络 + 图 2 极简连续色标散点风格）**：
   - 双栏对照时空可达性散点图（`Jump-Smash DSR` vs `Ground Hit LRS`，同轴 $T_{\mathrm{avail}} \in [0.64, 1.92]\text{ s}, d_{xy} \in [0, 1.50]\text{ m}$，各 1,280 局精确 `16 kHz`）：[fig_exp2_spatiotemporal_scatter.png](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatiotemporal_scatter.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatiotemporal_scatter.pdf)
   - 单栏独立时空可达性包络散点图（Ours 全量 1,792 局 $T_{\mathrm{avail}} \in [0.64, 2.51]\text{ s}$，叠加 `>80% DSR` / `50% DSR` / `Kinematic Limit` 实测等值线）：[fig_exp2_spatiotemporal_envelope_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatiotemporal_envelope_ours.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatiotemporal_envelope_ours.pdf)
3. **跨模态战术运动学散点图（$(z_{\mathrm{hit}}, \theta_{\mathrm{out}})$ & $(d_{\mathrm{land}}, v_{\mathrm{out}})$，$T_{\mathrm{opp}}$ 连续着色）**：
   - [fig_exp2_tactical_kinematics_scatter.png](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_tactical_kinematics_scatter.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_tactical_kinematics_scatter.pdf)
4. **场地空间成功率与落点分布对比图（各区 `LRS` vs `DSR` + 对手半场真实落点图）**：
   - [fig_exp2_spatial_lrs_vs_dsr.png](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatial_lrs_vs_dsr.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.2/fig_exp2_spatial_lrs_vs_dsr.pdf)
5. **完整汇总与原始仿真数据**：
   - 汇总 JSON：[exp2_all_summary.json](file:///home/autodrive/LZQW/EXP-paper/EXP.2/exp2_all_summary.json) · 配对统计检验：[exp2_paired_stats.json](file:///home/autodrive/LZQW/EXP-paper/EXP.2/exp2_paired_stats.json)
   - 原始 4,992 局数据目录：[data/](file:///home/autodrive/LZQW/EXP-paper/EXP.2/data/)
