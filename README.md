# QuadSmash: Whole-Body Badminton Jump-Smash & Receiving on Go2 + PiPER (21.47 kg)

Unified calibrated **`21.4696 kg` (`21.485 kg` PhysX)** Unitree Go2 EDU + AgileX PiPER 6-DoF Arm + AXFORCE80 Badminton Racket whole-body RL & control framework in exact **`16 kHz` PhysX** (`dt = 6.25e-5 s`, locked `V37` shuttlecock aerodynamic drag `k = 0.0254423 m^-1`, **100.0% real-robot Go2 69% SoC BMS safe**).

---

## 1. Demo Videos（扣球 & 接球演示视频）

> 点击下方动态预览图或高清链接即可直接下载 / 观看 **1080p 50 fps / 720p 30 fps** 完整 MP4 演示视频。

### 1.1 移动 + 原地 / 斜跳全模态羽毛球扣杀（8 Modes, 3D Feathered Shuttlecock, 1080p 50 fps）

涵盖 **原地跳扣（d=0）、左移跳扣、右移跳扣、直接左斜跳、直接右斜跳、前冲跳扣、直接前斜跳、网前急退跳扣** 共 8 种完整 `t = 0` 同步发球与起跳扣杀模态，球体采用 3D 羽毛球可视化建模（运动动力学严格保持锁定的 `V37` 气动阻力方程不变）。

[![8-Mode Jump-Smash Preview](docs/homepage_showcase/preview_jump_smash.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/demo_jump_smash_all_modes_shuttlecock.mp4)

- **完整高清视频（1920×1080, 50 fps, 44.8 s, 22 MB）**：
  - GitHub Release 高速直链：[demo_jump_smash_all_modes_shuttlecock.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/demo_jump_smash_all_modes_shuttlecock.mp4)
  - 仓库文件：[docs/homepage_showcase/demo_jump_smash_all_modes_shuttlecock.mp4](docs/homepage_showcase/demo_jump_smash_all_modes_shuttlecock.mp4)

---

### 1.2 全动作移动接球与连续多拍对拉（Grounded Normal-Hit & Multi-Shot Rally, 1080p 50 fps）

展示四足移动走位 + 6-DoF 机械臂全向接球回球（正手/反手/网前放网/后场挑球/左右侧移/跳后交接）以及连续 6 拍稳定对拉。

[![Normal-Hit Receiving Sim Preview](docs/homepage_showcase/preview_normal_hit_sim.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/01_normal_hit_all_actions_headed.mp4)

- **完整高清视频（1920×1080, 50 fps, 54.4 s, 29 MB）**：
  - GitHub Release 高速直链：[01_normal_hit_all_actions_headed.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/01_normal_hit_all_actions_headed.mp4)
  - 仓库文件：[docs/homepage_showcase/01_normal_hit_all_actions_headed.mp4](docs/homepage_showcase/01_normal_hit_all_actions_headed.mp4)

---

### 1.3 接球 Sim2Real 真机与动捕回球展示（Normal-Hit Sim2Real Showcase, 720p 30 fps）

展示 Go2 + PiPER 真机与动捕闭环下的中场高远球、网前小球、大跨步左右接球以及 4 拍连续接球实测对比。

[![Normal-Hit Sim2Real Preview](docs/homepage_showcase/preview_normal_hit_sim2real.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/06_test_eng7_normal_hit_showcase.mp4)

- **完整高清视频（1280×720, 30 fps, 43.6 s, 6.1 MB）**：
  - GitHub Release 高速直链：[06_test_eng7_normal_hit_showcase.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/06_test_eng7_normal_hit_showcase.mp4)
  - 仓库文件：[docs/homepage_showcase/06_test_eng7_normal_hit_showcase.mp4](docs/homepage_showcase/06_test_eng7_normal_hit_showcase.mp4)

---

## 2. Current Exp. 1 Simultaneous `t = 0` Jump-Smash Results（当前扣球实验表格与热力图）

严格物理自洽评测契约：**`t = 0` 羽毛球发球与机器人从初始站位静止起步严格同步**（无预走位等待、无 `snapshot.restore`、零测试集泄漏、所有不可达急停全部计入分母、100% 满足实测 Go2 69% SoC BMS 脉冲安全边界，精确 `16 kHz` PhysX）。

### 2.1 当前扣球对比总表（Table 1 Snapshot, Held-Out `HighClear128`, Exact `16 kHz`）

![Current v2 Jump-Smash Table 1](docs/homepage_showcase/table1_current_v2_preview.png)

| Method | Zone A CSSR (%) | Zone B CSSR (%) | Zone C1 CSSR (%) | Zone C2 CSSR (%) | Overall A+B+C1 (`N=384`) CSSR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static Jump (No-Move, v1 bounds) | 23.44 | 0.00 | 0.00 | 0.00 | 7.81 [5.53, 10.93] |
| 15 kg Vendor Walk + Bridge (v1 bounds) | 0.78 | 0.00 | 0.00 | 0.00 | 0.26 [0.05, 1.46] |
| No-Bridge Direct Jump (v1 bounds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Seq. 2.0 s Bridge M5 (v1 bounds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Ours v1 (`loco_v3` + Bridge v4, v1 bounds) | 59.38 | 32.81 | 6.25 | 0.78 | 32.81 [28.31, 37.66] |
| **Ours v2 Current (Oblique + `loco_v4` + Bridge v5)** | **82.03** | **85.16** | **76.56** | **27.34** | **81.25 [77.04, 84.84]** |
| *Anchor Reference `d = 0` (`N=128`)* | — | — | — | — | *84.38 [77.10, 89.65]* |

- 高清 PDF 表格：[docs/homepage_showcase/table1_current_v2_preview.pdf](docs/homepage_showcase/table1_current_v2_preview.pdf)
- 完整实验结果与报告分支：[`exp/exp1-zone-fixed128-results`](https://github.com/lzqw/unitree-smash/tree/exp/exp1-zone-fixed128-results)

---

### 2.2 当前扣球空间可达性极坐标热力图（Spatial Polar CSSR Map, Exact `16 kHz`）

极坐标统一定义为机器人在场地平面上相对起跳锚点的真实初始站位 $\Delta \boldsymbol{p}_0 = \boldsymbol{p}_{\text{base},xy}^{(0)} - \boldsymbol{p}_{\text{anchor},xy}^*$：上方 `90°` 为网前出生（需后退跑位，上方斜线区为真实 `x = 1.50 m` 球网物理不可达界），下方 `270°` 为后场出生（顺势前冲起跳扣杀），左右 `180° / 0°` 分别对应左半场右移与右半场左移。

![Current v2 Spatial Polar CSSR Heatmap](docs/homepage_showcase/polar_cssr_heatmap_v2_current.png)

- 高清 PDF 热力图：[docs/homepage_showcase/polar_cssr_heatmap_v2_current.pdf](docs/homepage_showcase/polar_cssr_heatmap_v2_current.pdf)

---

<details>
<summary><b>历史工程基线与 G00–G07 阶段文档（点击展开）</b></summary>

# QuadSmash：Codex /goal 实施与训练任务包

日期：2026-10-21。对象：Go2 + 标准 AgileX PiPER + 固定安装球拍；Isaac Lab；PPO。

**交接阅读入口（2026-10-22）：[给 GPT 的当前情况与代码导读](docs/GPT_HANDOFF_20261022.md)。**
包含真实结果、失败经过、关键程序、尚未验证的假设和可直接复制给 GPT 的问题。
代码与文本证据保存在本仓库；权重、完整运行记录及资产见
[交接附件与恢复说明](docs/HANDOFF_ARTIFACTS.md)。上传不代表训练验收通过。

**当前状态（2026-10-22）：G00–G03 已通过真实 Isaac Lab / GPU PhysX 工程验收；G04 已完成当前训练尝试，但未通过跳跃恢复验收；额外修订等待授权。**
生产资产为标准 PiPER、Go2、安装板和球拍组成的约 20.647 kg 浮动系统。
统一 794 维观测、18 维动作、原生 PPO、独立评测及可恢复检查点已实现。
最新状态与累计资源记录分别见 `status/STATUS.json`、`status/NEXT.md` 和 `status/GPU_LEDGER.json`。
工程通过或存在权重文件均不表示策略达到成功率要求；G04 的两个固定面板必须各达到 90%。

## 阅读顺序
- `AGENTS.md`：禁止事项、证据、预算与执行规则。
- `PLAN.md`：阶段依赖和任务清单。
- `TRAINING_SPEC.md`：算法、观测动作、课程与数值要求。
- `ACCEPTANCE.md`：通过标准及研究结论边界。
- `goals/Gxx_*.md`：本阶段实施细节、命令契约、失败处理。
- `configs/acceptance.json`：机器可读的验收条件。
- `status/STATUS.json`：初始全部 TODO，不得预填 PASSED。

## 已可运行的检查
```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tools/verify_goal.py --root . --goal G00
```

## 最小可交付边界
G00–G07 = 能审计的跳跃扣杀仿真基线。
G08–G09 = 可恢复状态初始化与恢复约束事件选择研究分支。
G10 = 冻结测试、消融、多种子及结论审计；结果可以是不支持方法优势。

</details>
