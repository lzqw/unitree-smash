# EXP-paper / EXP.1 — 论文级表格与极坐标热力图（$t = 0$ 同步发球与静止起步 v3 最终版）

> **评测契约**：物理自洽 **$t = 0$ 同步发球与静止起步（Simultaneous Launch & Move, `Zone-HighClear128` v3 锁定契约）**  
> **物理平台**：统一实测标定 `21.4696 kg`（`21.485 kg` PhysX）Unitree Go2 EDU + AgileX PiPER + AXFORCE80，**精确 `16 kHz`（`dt = 6.25e-5 s`）PhysX**，锁定 `V37` 气动阻力系数 $k = 0.0254423\text{ m}^{-1}$  
> **空间分区**：`Zone A [0, 0.06) m` / `Zone B [0.06, 0.34) m` / `Zone C1 [0.34, 0.50] m` / `Zone C2 (0.50, 1.20] m`（完全在无泄漏验证集 `val256` 标定锁定，测试集零泄漏）  
> **总计精确 16 kHz 实测规模**：**`6,816` 局**（10 组主对比与组件消融 × 512 局 + $d = 0$ 同步锚点 128 局 + 49 节点镜像配对极坐标网格 1,568 局），**`6,816 / 6,816`（`100.00%`）Go2 69% SoC BMS 安全**  
> **历史归档**：v1 同步版旧图备份于 [archive_v1_outputs/](file:///home/autodrive/LZQW/EXP-paper/EXP.1/archive_v1_outputs/)；早期顺序预走位 Exp. 1A 备份于 [archive_sequential_exp1a/](file:///home/autodrive/LZQW/EXP-paper/EXP.1/archive_sequential_exp1a/)。

---

## 一、论文表格清单（LaTeX 源码 + 300 DPI PNG + 矢量 PDF + CSV）

所有表格均由 [generate_exp1_simultaneous_tables.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/generate_exp1_simultaneous_tables.py) 直接从 [results_sim_highclear_v3/](file:///home/autodrive/LZQW/EXP.1/results_sim_highclear_v3/) 的精确 `16 kHz` JSON 全数据驱动生成，采用统一学术 `booktabs` 视觉风格（钢蓝 `#0F5C91` 与暖琥珀 `#C46A00` 无衬线分组表头、STIX 衬线数值、列最优加粗、斜体 $d = 0$ 参考行）：

1. **Table 1（Relaxed Complete-5 主表）**：[table1_exp1_zone_relaxed.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_relaxed.csv)
   - **Ours (`Step 31V`)** 在 Zone A / B / C1 / C2 呈现严格物理衰减：**89.06% → 86.72% → 74.22% ≫ 25.00%**，A+B+C1（$N = 384$）综合 **83.33% [79.28, 86.73]**（`AHR = 98.96%`、`SRR = 91.15%`、**0 摔倒**、**100.0% BMS**；$d = 0$ 同步锚点 **92.19% [86.22, 95.70]**），相对最强基线 `Static Jump (35.16%)` 提升 **`+48.17 pp`**（精确配对 McNemar $p = 2.72 \times 10^{-44}$）。
2. **Table 1（Strict Complete-5 主表）**：[table1_exp1_zone_strict.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_strict.csv)
   - **Ours (`Step 31V`)** 综合 **82.03% [77.88, 85.55]**（Zone A / B / C1 / C2：**87.50% → 85.16% → 73.44% ≫ 24.22%**；$d = 0$ **90.62% [84.33, 94.56]**；对 `Static Jump 33.33%` 精确配对 McNemar $p = 7.64 \times 10^{-45}$）。
3. **Table 2（五大核心组件消融与配对显著性，$N = 384$）**：[table2_exp1_ablation.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_ablation.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_ablation.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_ablation.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_ablation.csv)
   - 去掉斜向助跑起跳（`oblique_gain = 0`）：综合跌至 **78.91%**（`-4.42 pp`，精确 McNemar $p = 0.033$，Zone A 暴跌 `-9.37 pp`，摔倒 0 → 5）；
   - 去掉原生拍面下压瞄准（`pitch = 0`）：综合跌至 **79.95%**（`-3.38 pp`，Zone A 暴跌 `-8.59 pp` 且倒挂 A < B）；
   - 去掉因果双区间增益调度（`near_radius = 0`）：Zone A 跌 `-6.25 pp`（`89.06% → 82.81%`）且倒挂 A < B；
   - 退回旧版步态与桥接（`loco_v3 + tempo_bridge_v4`）：暴跌至 **17.45%**（`-65.88 pp`，$p = 1.33 \times 10^{-66}$，99 摔倒）；
   - 退回未适配 `Step 29D` 策略：暴跌至 **16.15%**（`-67.18 pp`，$p = 4.83 \times 10^{-68}$，68 摔倒）。
4. **Table 3（49 节点同球镜像配对极坐标可达性与各向异性审计，$N = 1{,}568$）**：[table3_exp1_polar_anisotropy.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_polar_anisotropy.csv)
   - 半径环合法均值严格单调递减：`r = 0` **87.5%** → `0.04 m` **87.1%** → `0.20 m` **82.8%** → `0.42 m` **78.6%** → `0.50 m` **71.0%** → `0.85 m` **7.5%** → `1.20 m` **2.5%**；后场 `270°` 前冲在 `0.85 m`（**21.9%**）与 `1.20 m`（**12.5%**）依然领先，近网跨网节点（$x \ge 1.206\text{ m}$）严格标记为物理不可达 `Net`。
5. **Table 4（系统迭代演进：v1 legacy → v2 Step 31U → v3 final）**：[table4_exp1_version_progression.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_version_progression.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_version_progression.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_version_progression.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_version_progression.csv)
   - 从 `v1 legacy (32.81%)` → `v2 Step 31U (78.12%)` → **`v3 final Step 31V (83.33%)`**（`v3` 相对同口径 `v2` 精确配对 McNemar $p = 0.042$ 显著提升，并彻底消除 `v2` 的 Zone A < B 倒挂）。

---

## 二、极坐标连续热力图（EditorialEmerald 色阶 + 统一浅灰虚线环 + 物理球网边界）

均由 [plot_polar_cssr_simultaneous.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/plot_polar_cssr_simultaneous.py) 从 `v3` 数据全自动绘制，极坐标严格锁死为场地平面初始相对站位 $\Delta\boldsymbol{p}_0 = \boldsymbol{p}_{\mathrm{base},xy}^{(0)} - \boldsymbol{p}_{\mathrm{anchor},xy}^*$（圆心精确对齐 $\boldsymbol{p}_{\mathrm{anchor},xy}^* = (0.7864, 0.0098)\text{ m}$），全图统一采用浅灰虚线同心环（`0.06 / 0.34 / 0.50 m`）、浅灰文字与标线、右侧 `CSSR (%)` 翠绿渐变色标及物理网面斜线遮罩：

1. **主图（Ours $t=0$ 同步连续 CSSR 极坐标热力图，$N = 1{,}952$ 合法局 + 256 跨网标记）**：[polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.pdf)
2. **纯 49 节点同球镜像配对网格版（$N = 1{,}568$，零来球难度混淆）**：[polar_cssr_heatmap_ours_polar41_matched.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours_polar41_matched.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours_polar41_matched.pdf)
3. **双栏对照图（Static Jump 无移动 `35.16%` vs. Ours `83.33%`）**：[polar_cssr_heatmap_static_vs_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.pdf)

---

## 三、完整数据与实验报告索引
- 汇总数据 JSON：[exp1_paper_all_tables.json](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_paper_all_tables.json) · 配对检验 JSON：[exp1_sim_mcnemar_summary.json](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_sim_mcnemar_summary.json)
- 完整同步实验技术报告：[EXP1_SIMULTANEOUS_REPORT.md](file:///home/autodrive/LZQW/EXP.1/EXP1_SIMULTANEOUS_REPORT.md)
- 演示视频（8 模态跳扣 + 3D 羽毛球）：[demo_jump_smash_all_modes_shuttlecock.mp4](file:///home/autodrive/LZQW/EXP-paper/EXP.1/demo_jump_smash_all_modes_shuttlecock.mp4)
- 打包验证压缩包：[exp1_simultaneous_highclear_v3_results_and_figures_20261212.zip](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_simultaneous_highclear_v3_results_and_figures_20261212.zip)
