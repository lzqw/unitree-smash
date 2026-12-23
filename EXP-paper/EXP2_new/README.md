# Exp. 2 (New) — Common-Target Controlled Comparison: Grounded Whole-Body Hit vs. Ours (Jump-Smash)

> **核心设计**：消除“不同落点距离导致飞行时间不可比”的混杂因素，让 **Grounded Whole-Body Hit** 与 **Ours — Jump-Smash** 在完全一致的物理与评测契约下，**真正瞄准并落入相同的两个冻结共同目标区（Panel A / Panel B）**。

## 1. 统一实验契约（`frozen_protocol.json`）
- **物理引擎与真羽毛球动力学**：精确 `16 kHz` PhysX（$dt = 62.50\,\mu\mathrm{s}$），真羽毛球空气阻力 $L = 4.1\text{ m}$（$k = 0.243902\text{ m}^{-1}$，$m = 5.2\text{ g}$，双方运行期自由落体实测均验证为 $k_{\mathrm{meas}} = 0.24382\text{ m}^{-1}$）。
- **机器人、球网与安全边界**：统一 `21.485 kg` 实测标定 Go2 EDU + AgileX PiPER + AXFORCE80 64 线床球拍、`1.524 m` 球网（$x = 1.50\text{ m}$）、统一世界坐标初始站位（Zones A+B+C1）、统一 `10 ms` 流式观测延迟 + `40 ms` 捕获锁定、统一 Go2 69% SoC BMS 保护（全部 `1,536/1,536 = 100.0%` BMS 安全）。
- **独立验证集冻结 → 留出集盲测**：在独立验证集 `val128` 上分别充分调优双方瞄准策略，并冻结两个**完全不重叠、等尺寸（`0.80 m × 1.20 m`）、关于中线 $y=0$ 对称**的目标区：
  - **Panel A（前中场共同目标区）**：$x \in [3.00, 3.80]\text{ m} \Leftrightarrow d_{\mathrm{land}} \in [1.50, 2.30]\text{ m},\ |y| \le 0.60\text{ m}$；
  - **Panel B（中场共同目标区）**：$x \in [3.80, 4.60]\text{ m} \Leftrightarrow d_{\mathrm{land}} \in [2.30, 3.10]\text{ m},\ |y| \le 0.60\text{ m}$。
- **统一计时定义**：所有飞行时间统一从 `16 kHz` PhysX 球拍与球分离时刻起算：
  $$T_{\mathrm{flight}} = t_{\mathrm{first\ landing}} - t_{\mathrm{release}}.$$

## 2. 留出测试集 `fixed128` 配对主表（每目标区 $N = 384$，总计 `1,536` 局）

| Target Evaluation | Method | Panel A $\theta_{\mathrm{out}}$ (°) ↓ | Panel A $v_{\mathrm{out}}$ (m/s) ↑ | Panel A $T_{\mathrm{flight}}$ (ms) ↓ | Panel B $\theta_{\mathrm{out}}$ (°) ↓ | Panel B $v_{\mathrm{out}}$ (m/s) ↑ | Panel B $T_{\mathrm{flight}}$ (ms) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paired Common-Target** ($n_{\mathrm{paired}}$: 228 / 136) | Grounded Whole-Body Hit | +54.6 ± 4.3 | 5.92 ± 0.45 | 1119.0 ± 62.5 | +42.2 ± 4.0 | 6.64 ± 0.42 | 1063.1 ± 53.9 |
| | **Ours — Jump-Smash** | **−21.5 ± 3.2** | **7.43 ± 0.54** | **478.8 ± 27.6** | **−12.6 ± 4.9** | **8.96 ± 0.66** | **546.2 ± 54.0** |
| **All In-Target Returns** ($N = 384$ per region) | Grounded Whole-Body Hit | +54.5 ± 4.2 | 5.91 ± 0.45 | 1117.7 ± 62.6 | +41.9 ± 4.1 | 6.62 ± 0.41 | 1058.8 ± 52.6 |
| | **Ours — Jump-Smash** | **−21.6 ± 3.3** | **7.43 ± 0.53** | **477.9 ± 28.6** | **−13.0 ± 4.3** | **8.94 ± 0.63** | **542.8 ± 47.7** |

## 3. 落点分布核对与配对统计审计
- **Panel A（$N=384,\ n_{\mathrm{paired}}=228$）**：
  - 实际配对落距：$d_{\mathrm{land}}^{\mathrm{Ours}} = 1.892 \pm 0.197\text{ m}$ vs. $d_{\mathrm{land}}^{\mathrm{Grounded}} = 1.944 \pm 0.206\text{ m}$（均值差仅 **`5.2 cm`**）；
  - 即使在 Ours 落点**更深**的 88 个配对（均值深 `+25.3 cm`：$2.035$ vs. $1.782\text{ m}$）中，Ours 仍 `100.0% (88/88)` 更快，平均节省 **`621.1 ms`**；
  - 配对 Wilcoxon 检验：$\Delta T_{\mathrm{flight}} = \mathbf{-640.2\text{ ms}}$（**2.34× 更快**，$p = 3.71 \times 10^{-39}$），$\Delta \theta_{\mathrm{out}} = -76.1^\circ$，$\Delta v_{\mathrm{out}} = +1.51\text{ m/s}$。
  - 结果明细：Grounded [命中目标 287、界内偏框 70、未触球 26、触网/短球 1、出界 0、安全故障 0，击球腾空 0/358]；Ours [命中目标 300、界内偏框 35、未触球 3、触网/短球 39、出界 0、安全故障 7]。
- **Panel B（$N=384,\ n_{\mathrm{paired}}=136$）**：
  - 实际配对落距：$d_{\mathrm{land}}^{\mathrm{Ours}} = 2.652 \pm 0.202\text{ m}$ vs. $d_{\mathrm{land}}^{\mathrm{Grounded}} = 2.660 \pm 0.203\text{ m}$（均值差仅 **`0.9 cm`**，KS 统计量 `0.0809`）；
  - 在 $|\Delta d_{\mathrm{land}}| \le 15\text{ cm}$ 的 61 个极窄等距配对（均值差 `-0.1 cm`）中，Ours 仍 `100.0% (61/61)` 更快，节省 **`516.2 ms`**；在 Ours 落点更深的 64 个配对中仍 `100.0% (64/64)` 更快，节省 **`498.1 ms`**；
  - 配对 Wilcoxon 检验：$\Delta T_{\mathrm{flight}} = \mathbf{-516.9\text{ ms}}$（**1.95× 更快**，$p = 4.60 \times 10^{-24}$），$\Delta \theta_{\mathrm{out}} = -54.8^\circ$，$\Delta v_{\mathrm{out}} = +2.31\text{ m/s}$。
  - 结果明细：Grounded [命中目标 242、界内偏框 69、未触球 29、触网/短球 44、出界 0、安全故障 0，击球腾空 0/355]；Ours [命中目标 214、界内偏框 108、未触球 47、触网/短球 11、出界 0、安全故障 4]。

## 4. 文件清单
- 冻结协议与审计：[frozen_protocol.json](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/frozen_protocol.json) · [exp2_new_audit_and_stats.json](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/exp2_new_audit_and_stats.json)
- 论文主表：[table_exp2_new_common_target.tex](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/exp2_new_table.csv)
- 优化三栏主图：[fig_exp2_new_common_target_3panel.png](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig_exp2_new_common_target_3panel.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig_exp2_new_common_target_3panel.pdf)
- 配对落距审计附图：[fig_exp2_new_paired_audit.png](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig_exp2_new_paired_audit.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig_exp2_new_paired_audit.pdf)
- 原始 `16 kHz` 仿真数据与 3D 轨迹：`data/{grounded_PanelA,grounded_PanelB,jumpsmash_PanelA,jumpsmash_PanelB}/`
- 独立验证集标定记录：`val128_calibration/`
- 实验与制图脚本：`scripts/`
