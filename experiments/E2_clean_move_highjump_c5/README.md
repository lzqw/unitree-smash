# `E2_clean_move_highjump_c5` — Calibrated `21.47 kg` Go2 + PiPER Jump-Smash & Move-to-Takeoff

完整技术方案、各阶段演进数据、压力测试短板与一键复验命令请直接阅读：**[CHAMPION_REPORT.md](CHAMPION_REPORT.md)**。

## 核心结论速览（2026-12-07，真 `16 kHz` PhysX，统一 `21.4696 kg` 模型）

| 评测项目（官方 `FIXED128`, `16 kHz`） | 最新冠军 (`Step 28 iter15`) | 对比旧 `20.71 kg` 最高纪录 (`Step 22B T5`) | 安全指标 |
| :--- | :---: | :---: | :--- |
| **原地起跳（Native `FIXED128`）** | **`REL 84.38% (108/128)`** / **`STR 78.91% (101/128)`** | `REL 79.69% (102/128)` / `STR 72.66% (93/128)` | `bg=4`, `rnet=0`, `BMS 128/128` (`10 ms`) |
| **标准跑动接管（`0.60 m` 助跑）** | **`REL 82.81% (106/128)`** / **`STR 78.12% (100/128)`** | — | `arr=128/128`, `bg=5`, `rnet=0` |
| **小范围随机站位跑动（`≤ 1.24 m`）** | **`REL 82.81% (106/128)`** / **`STR 82.03% (105/128)`** | — | `arr=127/128`, `bg=8`, `rnet=0` |
| **外部扰动压力（`perturbation_stress`）** | **`REL 80.47% (103/128)`** / **`STR 79.69% (102/128)`** | — | `arr=126/128`, `bg=7`, `rnet=1` |
| `VAL256`（开发验证集，跑动 / 原地） | 跑动 **`88.28% / 84.77%`** · 原地 **`83.59% / 81.25%`** | 原地 `88.67% / 77.73%` | `bg=7`, `rnet=0`, `BMS 512/512` |

> **重要透明度提示**：以上 `FIXED128` / `VAL256` 为无传感器观测噪声的 Clean 口径；在注入 IMU/编码器/来球观测噪声与摩擦扰动的 `sim2real_69soc_friction_f128` 压力测试中（Step 26j 实测），前置跑动到达率 `100%`，但跳扣主体成功率跌至 `19.53%`，且当前 `peak_piper_tau_ratio = 4.96×`。下一步重点为跳扣主体观测噪声 + 物理 DR 微调与实机臂力矩收敛。

## 目录结构

- `CHAMPION_REPORT.md` — 完整技术方案、训练演进表、压力测试分析与复验指南
- `final_2147kg_calibrated_champion/` — 归档冠军权重（`step28`, `step27b`, `step26j`, `loco_ppo_v3_sim2real`, `run_in_bridge_v4/v5`）、`MANIFEST.json` 与全部官方 `16 kHz` 评测 JSON
- `archive_legacy_2071kg_best/` — 旧 `20.71 kg` 模型最优基线汇总与官方 `FIXED128` JSON（`T5 / T7 / S20C`）
- `evidence_2147kg_progression/` — 从 `Step 25a` 零样本迁移到 `Step 28` 最终冠军各阶段 JSON 进度与验证记录
- `clean_highjump_controller.py`, `clean_residual_policy.py` — 4-Regime 因果门控跳扣控制器与变阻尼落地恢复实现
- `step25a..step28_*.py`, `step10d_*.py`, `step11_*.py`, `step12a_*.py`, `step18b_*.py`, `step27a_*.py`, `eval_val256_16khz.py` — 完整训练、SuperMimic 迁移、助跑桥训练与真 `16 kHz` 官方评测脚本（依赖同仓库 `experiments/move_to_takeoff_jumpspike/` 与 `experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda`）
