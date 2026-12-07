# ETH Normal Badminton Hitting (`eth_normal_hit`) 策略演进与 PhysX v2 评测报告

> **日期**：2026-12-07（PhysX v2 主线更新；保留 2026-12-04 MJX 基线对比）  
> **适用平台**：Unitree Go2 EDU + Orin NX 拓展坞 + 6061 铝盒/24V DC-DC + AgileX PiPER + `flange_link` + R2 夹具 + Li-Ning AXFORCE80（统一实测标定 [Go2_Piper_measured_calibrated.usda](assets/Go2_Piper_measured_calibrated.usda)，整机质量 **`21.470 kg`**）  
> **仿真口径**：全流程迁移至与本机 RTX 5080 同构的 **Isaac Sim 5.1.0.0 + Isaac Lab 0.47.2 + PhysX 5.1 GPU** 原生训练与评测（`500 Hz` Stage A/A2/B/C1/D1 → `1 kHz` Stage D2 精调与三套件评测 → `16 kHz` `FullRacketEnvV4` 64 条 AXFORCE80 线床 + 1.524 m 球网实球验收）。

---

## 一、PhysX v2 核心交付物与 SHA256 校验

主力权重、评测报告与 `M_phys` 契约数据集均归档于 `runs/champion_physx_v2/`（并保留原 MJX 基线归档 `runs/champion_final/`）：

| 文件 | 大小 | 用途说明 | SHA256（前 16 位） |
| :--- | :---: | :--- | :--- |
| `runs/champion_physx_v2/champion_physx_v2.pt` | `8.96 MB` | **PhysX v2 主力冠军检查点**（Stage D2 `it200_live`，1 kHz S1 `82.01%` / X-Ray `82.8%`） | `0dc1389b9888d9b6` |
| `runs/champion_physx_v2/policy_numpy_champion_physx_v2.npz` | `1.04 MB` | 纯 NumPy 100 Hz 部署推理包（CPU 64 样本实测与 `.pt` `max_diff = 8.64e-7`） | `ed0e0eb61e9edfc8` |
| `runs/champion_physx_v2/checkpoints/stage_d2_latest.pt` | `8.96 MB` | Stage D2 第 200 iter 完整检查点（内置 `ema_actor_state_dict`，即 1 kHz `82.6%` / 16 kHz `zh\|leg=41.94%` 的 `it200_ema`） | `bc3988f178a8c353` |
| `runs/champion_physx_v2/checkpoints/stage_d2_iter100.pt` | `8.96 MB` | Stage D2 第 100 iter 检查点（16 kHz 达成 **`100.0% (32/32)` 线床命中与过网**） | `58696e31e1a0d96b` |
| `runs/champion_physx_v2/eval_1khz_physx_benchmark.json` | `27.5 KB` | 原生 `1 kHz` PhysX 3 套件 + 4 档 PD 交接完整评测 JSON | `97350eb716de237e` |
| `runs/champion_physx_v2/m_phys_records_champion_physx_v2.jsonl` | `206 KB` | `champion_physx_v2` 导出的标准 `M_phys` 物理结果契约记录 | `223061d2c499dd5c` |
| `runs/champion_physx_v2/eval_physx16khz.json` | `20.6 KB` | `champion_physx_v2`（`it200_live`）锁定 `16 kHz` `FullRacketEnvV4`（`N=32`）评测 | `4c0adae366f1d08d` |
| `runs/champion_physx_v2/eval_physx16khz_it200_ema.json` | `20.7 KB` | `stage_d2_latest[it200_ema]` 同协议 `16 kHz`（`N=32`）评测 | `3ad8df05c50272b4` |
| `runs/champion_physx_v2/eval_physx16khz_it100_live.json` | `20.6 KB` | `stage_d2_iter100[live]` 同协议 `16 kHz`（`N=32`）评测 | `893a0287fee7faec` |
| `runs/champion_final/champion.pt` & `policy_numpy_champion.npz` | `13 MB` / `1.0 MB` | 2026-12-04 MJX 初版基线冠军（1 kHz PhysX 复测 S1 `51.71%`） | `4a678e9140a52930` |

---

## 二、关键算法与物理对齐修复（`71.8%` → `82.8%` 跃升核心）

1. **消除“躲难球”悬崖奖励（`rewards.py`、`train_eth_normal_hit.py`）**：
   - 早期 `--legal-fault-penalty 0.85` 配合 `--legal-bonus 280` 在 `contact_ok`（12 cm）边界制造了高达 `-238` 的负跳变悬崖，诱使策略主动放弃边缘难球（`miss>12cm` 反升至 `17.2%`）。
   - 修复为接触门控奖励 `legal_contact = contact_ok & legal`、`zone_contact = contact_ok & zone_match`，Stage D 配合 `--legal-bonus 130.0 --legal-fault-penalty 0.0`，将 `<8 cm` 命中率从 `64.93%`（Stage C1）拉升至 **`85.43%`**，`miss>12cm` 压低至 `4.3%~5.9%`。
2. **RK4 弹道过网余量鲁棒抬高（`shuttle_perception.py`）**：
   - 将 `solve_ballistic_return_command` 过网目标高度从 `(1.95 m, 2.25 m)` 提升至 **`(2.10 m, 2.55 m)`**（`front_drop` / 深区），在真实拍面误差下压低触网失误。
3. **随动站位、高球重叠区与自适应 KL 学习率（`config.py`、`train_eth_normal_hit.py`）**：
   - 收紧 `base_approach_coarse_dist_m: 0.60 → 0.35 m`、抬升 `high_ball_base_height_boost_m: 0.045 → 0.050 m`（改善 `[1.30, 1.48] m` 与跳扣交接高球带）；
   - 将 `NP3OConfig.min_lr` 下探至 `1.0e-5` 并新增 `--min-lr` CLI 参数，在低动作噪声（`arm_std = 0.050~0.085`）阶段改用 `adaptive KL`（`desired_kl = 0.006~0.008`）消除策略崩溃。

---

## 三、原生 `1 kHz` PhysX 多套件基准与演进对比

评测口径：Isaac Lab 原生 PhysX **`1 kHz`（`dt = 0.001 s`）**、关闭 DR 与噪声、`quadsmash_v2` 刚体弹性反弹（`e = 0.584, a_t = 0.730`）+ RK4 空气阻力飞行，网高 `1.524 m`：

| 候选阶段 | 综合分 | S1 `<8cm` / `<12cm` | S1 位置 / 法向 / 拍速误差 | S1 过网 / **合法回球率** | S1 跌倒 / BMS | **S2 100% 跳扣接管**（合法 / 跌倒） | **S3 13.1s 6 拍连打**（合法 / 跌倒） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `old_champion[live]`（MJX 初版） | `105.84` | `49.64%` / `79.50%` | `8.66 cm` / `12.12°` / `1.18 m/s` | — / **`47.48%`** | `0.39%` / `0.0%` | — | — |
| `old_champion[native]`（含 EMA） | `113.86` | `54.95%` / `81.44%` | `8.42 cm` / `12.27°` / `1.16 m/s` | `58.74%` / **`51.71%`** | `0.78%` / `0.0%` | `45.71%` / `0.0%` | `50.60%` (`1,512` 球) / `5.86%` |
| `stage_a2_latest[live]` | `147.49` | `48.56%` / `85.61%` | `8.93 cm` / `9.98°` / `1.20 m/s` | — / **`62.95%`** | `0.00%` / `0.0%` | — | — |
| `stage_b_latest300[live]` | `146.31` | `58.27%` / `87.41%` | `7.99 cm` / `10.59°` / `1.21 m/s` | — / **`65.83%`** | `0.39%` / `0.0%` | — | — |
| `stage_c1_best[it400_ema]` | `161.85` | `64.93%` / `87.77%` | `7.72 cm` / `9.41°` / `1.22 m/s` | `75.00%` / **`71.76%`** | `0.00%` / `0.0%` | `66.79%` / `0.39%` | `69.99%` (`1,516` 球) / `1.95%` |
| `stage_d1_latest[it500_ema]` (X-Ray) | — | `85.5%` / `94.9%` | `5.67 cm` / `7.93°` / `1.02 m/s` | — / **`81.2%`** | `0.2%` / `0.0%` | — | — |
| **`champion_physx_v2[d2_it200_live]`** | **`189.90`** | **`85.43%` / `94.06%`** | **`5.44 cm` / `7.54°` / `1.04 m/s`** | **`86.87%` / `82.01%`** | **`0.00%` / `0.0%`** | **`79.64%` / `0.0%`** | **`82.10%` (`1,514` 球) / `1.56%`** |

### `champion_physx_v2` 细分与 4 档 PD 交接鲁棒性（`1 kHz` PhysX）

- **1 kHz X-Ray 分带与失误拆解（`d2_xray_1khz_results.json`, `N=512`）**：
  - `it200_live` 总计 **`82.8%`**（核心带 `[0.78, 1.30] m`: **`86.6%`**, 高球重叠带 `[1.30, 1.48] m`: `65.6%`, `req_v <= 1.0 m/s`: **`93.1%`**）；失误仅余触网 `6.8%`、漏击 `5.9%`、出边线 `3.3%`、出底线 `1.2%`。
  - `it200_ema` 总计 **`82.6%`**（`<12 cm = 95.7%`, 高球重叠带 **`69.9%`**, `req_v <= 1.0 m/s`: **`93.6%`**, `miss>12cm = 4.3%`）。
- **S1 战术四区合法率**：`deep_left 80.6%`、`deep_center 86.4%`、`deep_right 77.6%`、`front_drop 83.8%`（网前与底线全覆盖，BMS 违规与过网违规均为 **`0.0%`**，S1 腿力矩峰值 `156.4 N·m`）。
- **4 档 PD 交接审计（`N=256`，`eval_1khz_physx_benchmark.json`）**：

| PD 体制 | `old_champion` 合法 / 跌倒 | **`champion_physx_v2` 合法 / 跌倒** | BMS 违规 |
| :--- | :---: | :---: | :---: |
| `jump_smash_kp25_kd050` | `40.94%` / `3.91%` | **`78.06%`** / `1.17%` | `0.0%` |
| `nominal_kp38_kd125` | `51.80%` / `0.0%` | **`81.29%`** / **`0.0%`** | `0.0%` |
| **`settle_kp38_kd145`**（跳扣着陆交接态） | `52.52%` / `0.0%` | **`84.89%`** / **`0.0%`** | `0.0%` |
| `stiff_kp42_kd100` | `50.72%` / `0.0%` | **`80.22%`** / **`0.0%`** | `0.0%` |

---

## 四、锁定 `16 kHz` PhysX `FullRacketEnvV4` 实球验收与已知现象说明

评测口径：`dt = 62.5 us`（`16 kHz`）、真实 64 条带 AXFORCE80 线床 + 悬挂式 `1.524 m` 规则网 + `RallyRulesV4` + 在线动捕 α-β 延迟补偿规划器（`N=32`, `--prep-seconds 0.40`, `seed=202699`, `robot_usd=measured_calibrated`）：

| 候选权重 | 线床命中率 | 过网率 | **合法回球率** | `zone_hit \| legal` | 触网 / BMS 违规 | 腿力矩峰值 | `body_ground_falls` | 失误明细 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `champion_physx_v2` (`it200_live`) | `96.88% (31/32)` | `96.88% (31/32)` | **`96.88% (31/32)`** | `29.03%` | `0` / `0` | `131.95 N·m` | `1`（仅 `ENV 9`） | `no_contact: 1` |
| `stage_d2_latest` (`it200_ema`) | `96.88% (31/32)` | `96.88% (31/32)` | **`96.88% (31/32)`** | **`41.94%`** | `0` / `0` | `150.92 N·m` | `1`（仅 `ENV 9`） | `frame_only: 1` |
| `stage_d2_iter100` (`it100_live`) | **`100.0% (32/32)`** | **`100.0% (32/32)`** | **`96.88% (31/32)`** | `35.48%` | `0` / `0` | `135.94 N·m` | `1`（仅 `ENV 9`） | `out_wide: 1` (`y=2.92 m`) |

> **关于 `ENV 9` 单例瞬时接地标志（`body_ground_falls = 1`）的透明记录**：  
> - 在 `N=32` 诊断（`it200_ema`）中，`ENV 9`（`origin=[32, 32, 0]`）于 `step=134`（`t=1.34 s`）机器狗直立状态下（`base_pos=[-0.902, -0.897, 0.359]`, `roll=1.9°, pitch=-5.1°`, `min_body_z=0.0226 m`）捕获到单个 `62.5 us` 子步 `36,097.32 N` 尖峰，导致 `body_ground_seen` 锁存；`it100_live` 下 `ENV 9` 仍完成了 `legal_return=True` 合法过网回球，其余 31/32 环境全程 `0` 跌倒。  
> - 在 `N=6` 同发球（Serve #9）并发复测中，`it200_live / it200_ema / it100_live / d1_it500_ema / it100_ema / d2_best_ema` 全部 6/6 取得 `legal=True, fall=False, max_bg_f=0.0 N`。后续可在 `N=32` 中配合 `SubstepFallObserver` 进一步定位并消除该网格索引/子步接触尖峰。

---

## 五、本地 CPU 快速校验

```bash
# 1. CPU 单元测试（13/13 通过）
PYTHONPATH=experiments CUDA_VISIBLE_DEVICES="" /home/autodrive/Isaac/env_isaaclab/bin/python \
  -m pytest -q experiments/eth_normal_hit/tests/test_eth_normal_hit_cpu.py

# 2. 纯 NumPy 推理与 .pt/.npz 位级一致性校验（max diff = 8.64e-7）
PYTHONPATH=experiments CUDA_VISIBLE_DEVICES="" /home/autodrive/Isaac/env_isaaclab/bin/python -c "
import torch, numpy as np
from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
from eth_normal_hit.models import NumpyEthNormalHitPolicy
actor, _, _ = load_actor_from_checkpoint('experiments/eth_normal_hit/runs/champion_physx_v2/champion_physx_v2.pt', 'cpu')
pol = NumpyEthNormalHitPolicy('experiments/eth_normal_hit/runs/champion_physx_v2/policy_numpy_champion_physx_v2.npz')
x = torch.randn(64, 104)
with torch.no_grad(): y_pt = actor.mean_action(x).numpy()
y_np = np.stack([pol.act(x[i].numpy()) for i in range(64)])
print('max diff:', float(np.max(np.abs(y_pt - y_np))))
"
```
