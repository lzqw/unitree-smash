# Exp. 2 — Tactical Advantage of Jump-Smash vs. Ground Hit & Spatiotemporal Reachability Envelope

> **评测契约**：在完全相同的留出测试集 **`Zone-HighClear128`** 来球轨迹（$t = 0$ 同步发球与静止起步、统一标定 `21.4696 kg` Go2+PiPER、精确 `16 kHz` PhysX `dt = 6.25e-5 s`、64 线床 AXFORCE80 + `1.524 m` 规则球网、锁定 `V37` 阻力 $k = 0.0254423\text{ m}^{-1}$）上，对 **Ours (`Jump-Smash, Step 31V`)** 与 **Ground Hit (`eth_normal_hit` 冠军权重 `champion_physx_v2.pt`)** 进行严格配对对比与时空可达性扫参。  
> **总计精确 `16 kHz` 实测规模**：**`4,992` 局**（主对比 3 组 × 640 局 = `1,920` 局 + 时空可达性扫参 `Jump-Smash 1,792` 局 + `Ground Hit 1,280` 局），**`4,992 / 4,992`（`100.00%`）Go2 69% SoC BMS 安全**。  
> **实验代码路径**：[/home/autodrive/LZQW/EXP2/](file:///home/autodrive/LZQW/EXP2/)  
> **数据与图表路径**：[/home/autodrive/LZQW/EXP-paper/EXP.2/](file:///home/autodrive/LZQW/EXP-paper/EXP.2/)

---

## 一、核心实验结论（Table 2 主对比，Overall A+B+C1, $N = 384$）

| Method | LRS (%) ↑ | $z_{\mathrm{hit}}$ (m) ↑ | $t_{\mathrm{int}}$ (s) ↓ | $\theta_{\mathrm{out}}$ (°) ↓ | $v_{\mathrm{out}}$ (m/s) ↑ | $d_{\mathrm{land}}$ (m) | $T_{\mathrm{flight}}$ (s) ↓ | $T_{\mathrm{net}}$ (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground Hit (Front-Drop) | **93.23** | 1.23±0.02 | 1.859±0.047 | +51.3±3.5 | 7.41±0.31 | 4.91±0.39 | 1.335±0.063 | 1.198±0.059 |
| Ours (Jump-Smash) | 84.90 | **1.86±0.03** | **1.786±0.050** | **−29.3±5.2** | **7.99±0.72** | 1.95±0.30 | **0.345±0.032** | **0.287±0.032** |

> 注：$d_{\mathrm{land}} = x_{\mathrm{land}} - 1.50\text{ m}$ 为描述性空间落点指标，不设优劣方向且不做加粗；$T_{\mathrm{flight}}$（击球至首次落地时间）为核心战术主指标，$T_{\mathrm{net}}$ 为过网至首次落地时间；各分区（Zone A/B/C1 及 $d=0$ 参考锚点）与 Ground Hit Nominal 完整数据保留于 [exp2_all_summary.json](file:///home/autodrive/LZQW/EXP-paper/EXP.2/exp2_all_summary.json)。

**物理机制与严格配对检验（同来球 $N=384$，Ours vs. Ground Hit Front-Drop）**：
1. **统一规则高回球可靠性**：双方在相同来球上均实现高合法回球率（Ground Hit Front-Drop `LRS = 93.23%`，Ours Jump-Smash `LRS = 84.90%`，全 1,920 局 `100.0%` BMS 安全）。
2. **几何铁律的硬隔离**：Ground Hit 在下游 $z_{\mathrm{hit}} = 1.23\text{ m}$ 处击球，低于 `1.524 m` 球网，被迫以仰角 $\theta_{\mathrm{out}} = +51.3^\circ$ 高挑过网，落点位于后场 $d_{\mathrm{land}} = 4.91\text{ m}$，击球至落地时间高达 **`1.335 s`**（过网至落地 **`1.198 s`**）。
3. **起跳扣杀解锁下压攻击与极致战术时间压缩**：Jump-Smash 将击球点拔高 **`+0.63 m`**（Wilcoxon $p = 1.25\times 10^{-58}$）、提前 **`73 ms`** 截击（$p = 1.25\times 10^{-58}$）、将出球仰角下压 **`−80.4°`** 至 **`−29.3°`**（$p = 1.25\times 10^{-58}$）、提升出球速度 **`+0.57 m/s`**（$p = 4.53\times 10^{-29}$），并将核心战术时间 $T_{\mathrm{flight}}$ 压缩 **`0.989 s`**（`1.335 s → 0.345 s`，降幅 `74.2%`，Wilcoxon $p = 1.47\times 10^{-53}$），过网时间 $T_{\mathrm{net}}$ 压缩 **`0.909 s`**（`1.198 s → 0.287 s`，降幅 `76.0%`，Wilcoxon $p = 1.47\times 10^{-53}$）。

---

## 二、论文表格与可视化图表清单

1. **论文主表（经典极简黑白衬线 `booktabs` 三线表，8 项指标）**：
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
