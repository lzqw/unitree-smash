# Exp. 2 (New) — Common-Target Controlled Comparison: Grounded Whole-Body Hit vs. Ours (Jump-Smash)

> **核心设计**：消除“不同落点距离导致飞行时间不可比”的混杂因素，让 **Grounded Whole-Body Hit** 与 **Ours — Jump-Smash** 在完全一致的物理与评测契约下，**真正瞄准并落入相同的两个冻结共同目标区（Panel A / Panel B）**。

## 1. 统一实验契约（`frozen_protocol.json`）
- **物理引擎与真羽毛球动力学**：精确 `16 kHz` PhysX（$dt = 62.50\,\mu\mathrm{s}$），真羽毛球空气阻力 $L = 4.1\text{ m}$（$k = 0.243902\text{ m}^{-1}$，$m = 5.2\text{ g}$，双方运行期自由落体实测均验证为 $k_{\mathrm{meas}} = 0.24382\text{ m}^{-1}$）。
- **机器人、球网与安全边界**：统一 `21.485 kg` Go2 EDU + AgileX PiPER + AXFORCE80 64 线床球拍、`1.524 m` 球网（$x = 1.50\text{ m}$）、统一世界坐标初始站位（Zones A+B+C1）、统一 `10 ms` 流式观测延迟 + `40 ms` 捕获锁定、统一 Go2 69% SoC BMS 保护（全部 `1,536/1,536 = 100.0%` BMS 安全；Grounded 击球腾空 `0/358` & `0/355`）。
- **冻结的两个不重叠、等尺寸共同目标区（均 `0.80 m × 1.20 m`，关于中线 $y=0$ 对称）**：
  - **Panel A（前中场目标区）**：$d_{\mathrm{land}} \in [1.50, 2.30]\text{ m},\ |y| \le 0.60\text{ m}$（$x \in [3.00, 3.80]\text{ m}$）；
  - **Panel B（中场目标区）**：$d_{\mathrm{land}} \in [2.30, 3.10]\text{ m},\ |y| \le 0.60\text{ m}$（$x \in [3.80, 4.60]\text{ m}$）。
- **统一时间与指标定义**：
  - 来球至出球：$T_{\mathrm{pre}} = t_{\mathrm{release}} - t_{\mathrm{launch}}$（发球 $t=0$ 至球拍–球分离）；
  - 出射角 $\theta_{\mathrm{out}}$（°）与出球速度 $v_{\mathrm{out}}$（m/s）；
  - 来球至落地：$T_{\mathrm{total}} = t_{\mathrm{first\ landing}} - t_{\mathrm{launch}} = T_{\mathrm{pre}} + T_{\mathrm{flight}}$。

## 2. 留出测试集 `fixed128` 配对主表（每目标区 $N = 384$，总计 `1,536` 局）

| Target Evaluation | Method | Panel A $T_{\mathrm{pre}}$ (ms) ↓ | Panel A $\theta_{\mathrm{out}}$ (°) | Panel A $v_{\mathrm{out}}$ (m/s) ↑ | Panel A $T_{\mathrm{total}}$ (ms) ↓ | Panel B $T_{\mathrm{pre}}$ (ms) ↓ | Panel B $\theta_{\mathrm{out}}$ (°) | Panel B $v_{\mathrm{out}}$ (m/s) ↑ | Panel B $T_{\mathrm{total}}$ (ms) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paired Common-Target** ($n_{\mathrm{paired}}$: 228 / 136) | Grounded Whole-Body Hit | 1888.2 ± 51.2 | +54.6 ± 4.3 | 5.92 ± 0.45 | 3007.2 ± 84.5 | 1892.1 ± 52.8 | +42.2 ± 4.0 | 6.64 ± 0.42 | 2955.2 ± 72.7 |
| | **Ours — Jump-Smash** | **1788.7 ± 51.9** | −21.5 ± 3.2 | **7.43 ± 0.54** | **2267.5 ± 50.6** | **1794.9 ± 53.8** | −12.6 ± 4.9 | **8.96 ± 0.66** | **2341.1 ± 74.1** |
| **All In-Target Returns** ($N = 384$ per region) | Grounded Whole-Body Hit | 1892.7 ± 54.5 | +54.5 ± 4.2 | 5.91 ± 0.45 | 3010.5 ± 85.5 | 1889.9 ± 55.0 | +41.9 ± 4.1 | 6.62 ± 0.41 | 2948.7 ± 74.8 |
| | **Ours — Jump-Smash** | **1790.9 ± 53.2** | −21.6 ± 3.3 | **7.43 ± 0.53** | **2268.7 ± 52.7** | **1796.5 ± 53.5** | −13.0 ± 4.3 | **8.94 ± 0.63** | **2339.3 ± 68.8** |

## 3. 核心结论与配对审计
- **最高触球高度**：Ours — Jump-Smash 最高触球高度 **`1.89 m`**（均值 `1.83 m`，高出 `1.524 m` 球网 `+0.37 m`） vs. Grounded Whole-Body Hit 最高触球高度 **`1.27 m`**（均值 `1.23 m`，低于球网 `-0.25 m`）。
- **Panel A（$n_{\mathrm{paired}} = 228$，配对落距差 `5.2 cm`）**：提前 **`99.5 ms`** 出球（$T_{\mathrm{pre}}$，$p = 3.71 \times 10^{-39}$），出射角由 `+54.6°` 变为 `−21.5°`，出球速度提升 `+1.51 m/s`，来球至落地总耗时 $T_{\mathrm{total}}$ 压缩 **`739.7 ms`**（$p = 3.71 \times 10^{-39}$）。
- **Panel B（$n_{\mathrm{paired}} = 136$，配对落距差 `0.9 cm`）**：提前 **`97.2 ms`** 出球（$T_{\mathrm{pre}}$，$p = 4.60 \times 10^{-24}$），出射角由 `+42.2°` 变为 `−12.6°`，出球速度提升 `+2.31 m/s`，来球至落地总耗时 $T_{\mathrm{total}}$ 压缩 **`614.1 ms`**（$p = 4.60 \times 10^{-24}$）。

## 4. 文件清单
- **论文主表**：[table_exp2_new_common_target.tex](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.tex) · [PNG](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/table_exp2_new_common_target.pdf) · [CSV](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/exp2_new_table.csv)
- **图一（来球到回球完整轨迹 + 触球点旁直接标注最高触球高度）**：[fig1_exp2_new_full_trajectory.png](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig1_exp2_new_full_trajectory.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig1_exp2_new_full_trajectory.pdf)
- **图二（$\theta_{\mathrm{out}}$ vs. $v_{\mathrm{out}}$ 散点图，圆圈=普通击球 / 三角=跳扣，颜色深浅=$T_{\mathrm{total}}$）**：[fig2_exp2_new_theta_v_total_scatter.png](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig2_exp2_new_theta_v_total_scatter.png) · [PDF](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/fig2_exp2_new_theta_v_total_scatter.pdf)
- **协议、统计与脚本**：[frozen_protocol.json](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/frozen_protocol.json) · [exp2_new_audit_and_stats.json](file:///home/autodrive/LZQW/EXP-paper/EXP2_new/exp2_new_audit_and_stats.json) · `scripts/` · `data/`
