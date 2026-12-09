# EXP-paper / EXP.1 — 论文级表格与极坐标热力图（$t = 0$ 同步发球与静止起步契约）

> **评测契约**：物理自洽 **$t = 0$ 同步发球与静止起步（Simultaneous Launch & Move, `Zone-HighClear128`）**  
> **物理平台**：统一实测标定 `21.4696 kg` Go2 EDU + PiPER + Racket USD，**精确 `16 kHz`（`dt = 6.25e-5 s`）PhysX**  
> **总计精确 16 kHz 实测规模**：**`4,288` 局合法仿真（+ `320` 跨网拦截标记）= `4,608` 局**（6 组主对比方法 × 512 局 + `d=0` 同步锚点 128 局 + 41 节点 +3 近网镜像极坐标网格 1,088 局），**`100.0%` BMS 安全**，**零测试集泄漏**  
> **历史归档**：早期顺序预走位契约（Exp. 1A `Zone-FIXED128`）表格与图完整备份于 [archive_sequential_exp1a/](file:///home/autodrive/LZQW/EXP-paper/EXP.1/archive_sequential_exp1a/)。

---

## 一、论文表格清单（LaTeX 源码 + 300 DPI PNG + 矢量 PDF）

所有表格均由 [generate_exp1_simultaneous_tables.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/generate_exp1_simultaneous_tables.py) 直接从 [results_sim_highclear/](file:///home/autodrive/LZQW/EXP.1/results_sim_highclear/) 的精确 `16 kHz` JSON 生成，保持统一学术 `booktabs` 视觉风格（钢蓝 `#0F5C91` 与暖琥珀 `#C46A00` 无衬线分组表头、STIX/Computer Modern 衬线数值、列最优加粗、斜体 $d = 0$ 参考行）：

1. **Table 1（Relaxed Complete-5 主表）**：[table1_exp1_zone_relaxed.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_relaxed.csv)
   - Ours 在 Zone A / B / C1 / C2 呈现真实物理衰减：**59.38% → 32.81% → 6.25% → 0.78%**，A+B+C1（$N = 384$）综合 **32.81% [28.31, 37.66]**（$d = 0$ 同步锚点 **67.19%**、`AHR = 91.41%`、`LRS = 78.12%`）。
2. **Table 1（Strict Complete-5 主表）**：[table1_exp1_zone_strict.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_strict.csv)
   - Ours 综合 **30.47% [26.08, 35.25]**（Zone A / B / C1 / C2：**56.25% → 28.91% → 6.25% → 0.78%**；$d = 0$ **58.59%**）。
3. **Table 2（Track A 战术回球质量 + 安全审计 + 配对 McNemar 显著性）**：[table2_exp1_track_a_tactical.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.pdf) · [McNemar JSON](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_sim_mcnemar_summary.json)
   - Ours 取得全场最高 `LRS = 40.36% [35.58, 45.34]`（Zone A `69.53%`, $d=0$ `78.12%`）、最高平均击球高度 `z_hit = 1.857 ± 0.038 m`、最低全场摔倒数（`78/384`，其余基线 `112–375`），并对全部 5 组基线达到极显著胜出（`CSSR_rel` $p \le 1.73 \times 10^{-5}$，`LRS` $p \le 2.15 \times 10^{-14}$）。
4. **Table 3（41 节点 +3 近网镜像配对极坐标各向异性与球网边界审计，$N = 1{,}408$）**：[table3_exp1_polar_anisotropy.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1_polar_anisotropy.pdf)
   - 严格锁死场地平面初始相对站位定义，显式标记 $x_{\mathrm{spawn}} > 1.195\text{ m}$ 跨网拦截节点；后场前冲（`270°`）在 `0.95 m` 与 `1.25 m` 仍分别保持 **56.2%** 与 **28.1%** CSSR，并在 `1.55 m`（Zone C2）自然衰减至 **0.0%**。
5. **Table 4（评测契约诊断：顺序预走位 Exp. 1A vs. $t = 0$ 同步起跑 Exp. 1B-HighClear）**：[table4_exp1_contract_diagnosis.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_contract_diagnosis.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_contract_diagnosis.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table4_exp1_contract_diagnosis.pdf)
   - 量化对比顺序预走位导致的 `85.94% → 85.94% → 85.16%` 水平平台，以及切换至 $t = 0$ 同步时钟后旧 `M5 2.0 s` 刚性助跑桥的归零崩塌（`85.68% → 0.00%`）。

---

## 二、极坐标连续热力图（EditorialEmerald 高级色阶 + 统一浅灰虚线环 + 物理球网边界）

均由 [plot_polar_cssr_simultaneous.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/plot_polar_cssr_simultaneous.py) 绘制，严格锁死极坐标为初始相对站位 $\Delta\boldsymbol{p}_0 = \boldsymbol{p}_{\mathrm{base},xy}^{(0)} - \boldsymbol{p}_{\mathrm{anchor},xy}^*$（圆心精确对齐 $\boldsymbol{p}_{\mathrm{anchor},xy}^* = (0.7924, 0.0098)\text{ m}$，消除 `180°` 语义歧义与中心偏置）：
- 上方 **`90°`**：`Near-Net Spawn (Backward Retreat)` + 物理网面边界线与斜线遮罩 `Net Plane / Opponent Half (Blocked, x > 1.50 m)`
- 下方 **`270°`**：`Rear-Court Spawn (Forward Approach)`（呈现真实的四足前冲水滴/卵形可达包络，深入 Zone C1 至 `1.25 m` 并于 Zone C2 归零）
- 左/右 **`180°` / `0°`**：`Left-Court (Right Strafe)` vs `Right-Court (Left Strafe)`（全域误差仅 `0.8–1.8 pp`，严格左右对称）

1. **主图（Ours $t=0$ 同步连续 CSSR 极坐标热力图，$N = 1{,}728$ 合法局 + 320 跨网标记）**：[polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.pdf)
2. **纯 41 节点（+3 近网）同球镜像网格版（$N = 1{,}408$，零球难度混淆）**：[polar_cssr_heatmap_ours_polar41_matched.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours_polar41_matched.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours_polar41_matched.pdf)
3. **双栏对照图（Static Jump 无移动基线 vs. Ours $t=0$ 同步控制）**：[polar_cssr_heatmap_static_vs_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.pdf)

---

## 三、完整数据与实验报告索引
- 汇总数据 JSON：[exp1_paper_all_tables.json](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_paper_all_tables.json)
- 完整同步实验技术报告：[EXP1_SIMULTANEOUS_REPORT.md](file:///home/autodrive/LZQW/EXP.1/EXP1_SIMULTANEOUS_REPORT.md)
- 历史 Exp. 1A 完整报告：[EXP1_REPORT.md](file:///home/autodrive/LZQW/EXP.1/EXP1_REPORT.md)
