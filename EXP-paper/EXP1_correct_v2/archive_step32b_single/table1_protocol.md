# 实验一 Table 1 评测说明

本版只列已确定的第一条对比基线 PPO 和 Ours。斜体行是 Ours 在零偏移起点的独立参考。旧配置产生的候选结果保留在 `data/`，不参与主表排名或统计。

## PPO 的定义

本次评测使用在 Step 32B 中经过 PPO 微调的主策略，加载 `step32b_real_shuttle_L41_champion.pt` 的 `actor`，不做额外训练。该策略与 `REAL_SHUTTLE/train/step32b_real_shuttle_polish_16khz/iter_08.pt` 的 31 个状态张量逐项相同。Step 32B 的 PPO 更新作用于 `actor.approach` 分支，保留已有的基础网络和恢复分支。训练代码见 [step32b_real_shuttle_2regime_polish_16khz.py](../../REAL_SHUTTLE/train/step32b_real_shuttle_2regime_polish_16khz.py)。

PPO 和 Ours 共用移动策略、起跳衔接策略和基础控制器。PPO 对所有来球都使用同一跳杀策略，交接阈值固定为剩余 0.788 秒，关闭分场景专家切换、动作修正、动态交接和 Stage 4 站立恢复。该行衡量现有分阶段控制系统下单个跳杀策略的表现，不能解读为从零训练的端到端 PPO。两行之间有多项策略和控制差异，分数差不能归因于某个单独模块。

## 评测与统计

- 在 16 kHz PhysX 中同时发球和起步。气动长度 4.1 m，观测延迟 40 ms，启用 Go2 和 PiPER 执行器限幅。交接位置偏差超过 0.16 m 而中止的回合保留在分母内。
- FIXED128 的 128 个发球在 A、B、C1、C2 各评一次，每个方法共 512 回合。总体列只汇总 A、B、C1 的 384 回合。C2 和零偏移参考单列。
- 按试次编号核对发球 ID、分区、起点、偏移距离、飞行时间。严格和宽松评分来自同一批回合。
- 沿用项目的逐回合 Wilson 95% 置信区间和双侧精确 McNemar 检验。相同发球跨区重复使用，区间和检验未做按发球聚类的校正。

## 文件和复现

评测参数记录在 [contract_args_ppo.txt](data/contract_args_ppo.txt)，逐球记录和汇总分别保存在 [episodes.json](data/M_ppo/episodes.json) 和 [summary.json](data/M_ppo/summary.json)。下列命令会跳过已有完整输出的评测，并重新生成 Table 1 的严格版、宽松版和统计摘要。

```bash
cd /home/autodrive/LZQW
bash REAL_SHUTTLE/exp1_correct_v2/run_exp1_correct_suite.sh ppo
/home/autodrive/anaconda3/envs/jax/bin/python REAL_SHUTTLE/exp1_correct_v2/generate_exp1_correct_tables.py --table1-only
```

原六个候选方法可通过同一脚本的 `diagnostics` 参数独立复现。
