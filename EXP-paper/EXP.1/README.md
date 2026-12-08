# Exp. 1 论文表格、LaTeX 源码与高清图片包（`/home/autodrive/LZQW/EXP-paper/EXP.1`）

> **数据来源**：全部数据直接读取自 [EXP.1](file:///home/autodrive/LZQW/EXP.1/EXP1_REPORT.md) 精确 `16 kHz`（`dt = 6.25e-5 s`）、统一实测标定 `21.4696 kg`（`Go2_Piper_measured_calibrated.usda`）`3,968` 局实测结果，**零占位符、零估算值**。  
> **自动复现脚本**：[generate_exp1_paper_tables.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/generate_exp1_paper_tables.py)

---

## 一、LaTeX 导言区配置（复现图示风格）

在论文主 `.tex` 导言区添加以下配置，即可原样编译出彩色无衬线分组标题 + `booktabs` 断线 + 衬线数字的顶会版式：

```latex
\usepackage{booktabs, multirow, xcolor, array, graphicx}
\usepackage[labelfont={sf,bf}, textfont=rm, labelsep=quad]{caption}
\definecolor{ZoneBlue}{RGB}{15, 92, 145}
\definecolor{SummaryAmber}{RGB}{196, 106, 0}
```

---

## 二、目录清单

### 1. 论文表格（LaTeX `.tex` + 300 DPI 高清 `.png` + 矢量 `.pdf`）

| 表格 | 用途说明 | LaTeX 源码 | 渲染预览图 / 矢量 PDF |
| :--- | :--- | :--- | :--- |
| **Table 1 (Strict)** | **主表（严格 Complete-5 口径 `CSSR_str`）**：`Zone A / B / C1 / Overall (N=384)` 全套 `AHR↑ / TSR↑ / SRR↑ / CSSR↑ [95% CI]`，含 6 组完整 `Zone-FIXED128` 实测方法 + 2 组 `d=0` 参考锚点 | [table1_exp1_zone_strict.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.tex) | [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.png) / [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_strict.pdf) |
| **Table 1 (Relaxed)** | **主表宽松口径版（`CSSR_rel`）**：同版式宽松指标（`Ours` Zone A `84.38%` / B `80.47%` / C1 `83.59%` / Overall **`82.81% [78.72, 86.26]`**） | [table1_exp1_zone_relaxed.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.tex) | [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.png) / [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table1_exp1_zone_relaxed.pdf) |
| **Table 2 (Track A)** | **Track A 跨模态战术质量表**：`LRS↑ [95% CI]`、击球高度 $z_{\mathrm{hit}}\uparrow$、下压角 $\theta_{\mathrm{out}}\downarrow$、初速 $v_{\mathrm{out}}\uparrow$、对手反应时间 $T_{\mathrm{opp}}\downarrow$ | [table2_exp1_track_a_tactical.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.tex) | [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.png) / [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table2_exp1_track_a_tactical.pdf) |
| **Table 3 (Exp. 1B)** | **零预热同步发球 & 外生固定时钟拦截表（回应审稿人缺口一）**：`t_launch = 0.00 s` `FIXED128 (N=128)` 与 `d × T_avail` 外生热图（`N=576`）汇总 | [table3_exp1b_zerowait_exogenous.tex](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1b_zerowait_exogenous.tex) | [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1b_zerowait_exogenous.png) / [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP.1/table3_exp1b_zerowait_exogenous.pdf) |

### 2. 极坐标连续热力图 & 论文曲线图（300 DPI PNG + 矢量 PDF）
- **极坐标真实数据连续热力图（[plot_polar_cssr_heatmap.py](file:///home/autodrive/LZQW/EXP-paper/EXP.1/plot_polar_cssr_heatmap.py)）**：
  - [polar_cssr_heatmap_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.png) / [polar_cssr_heatmap_ours.pdf](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_ours.pdf)：`Ours (M5)` 基于 `512` 局真实 `16 kHz` 数据（`Zone-FIXED128` 384 局 + `M0a d=0` 128 局）极坐标核回归平滑等高线热力图（全浅灰线/字、三环统一虚线、`CSSR (%)` 色标）
  - [polar_cssr_heatmap_static_vs_ours.png](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.png) / [polar_cssr_heatmap_static_vs_ours.pdf](file:///home/autodrive/LZQW/EXP-paper/EXP.1/polar_cssr_heatmap_static_vs_ours.pdf)：`Static Jump (M1)` vs `Ours (M5)` 双图并排对比版
- **`figures/` 中原 Exp. 1 四张论文图**：
  - `fig1_zone_cssr_comparison.png/.pdf`：跨分区 `CSSR` 主对比柱状图
- `fig2_control_funnel_and_directions.png/.pdf`：Track B 控制漏斗与四向正交各向同性图
- `fig3_distance_vs_performance_and_timing.png/.pdf`：连续偏移距离曲线、走位运动学与 BMS 安全边界
- `fig4_exogenous_distance_time_heatmap.png/.pdf`：Exp. 1B 外生固定时钟 $d \times T_{\mathrm{avail}}$ 实时拦截热图与零预热 `FIXED128` 对比

### 3. 结构化数据导出
- [exp1_zone_strict.csv](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_strict.csv) & [exp1_zone_relaxed.csv](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_zone_relaxed.csv)：主表干净 CSV
- [exp1_paper_all_tables.json](file:///home/autodrive/LZQW/EXP-paper/EXP.1/exp1_paper_all_tables.json)：全部表格底层 JSON 汇总
