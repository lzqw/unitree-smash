# 实验一 Table 1 跳杀对比

[严格评分](table1_exp1_zone_strict.pdf) · [宽松评分](table1_exp1_zone_relaxed.pdf) · [逐区统计](exp1_paper_all_tables.json) · [配对检验](exp1_sim_mcnemar_summary.json)

## 两条从零训练的基线

第一行 PPO 和第二行 AMP 各用一个独立的 18 维连续动作策略。移动、衔接、跳杀和落地均不加载项目已有的策略权重。两者共用机器人几何、执行器约束、场地和因果来球预测器。移动使用同一套解析对角小跑，根据位置误差、速度和偏航生成关节目标。步态参数用独立仿真的合成起点校准。预计距击球 0.788 秒时直接交给各自的策略，起跳和挥拍过程中没有残差控制器、专家切换或动作修正。策略执行 72 步后平滑回到默认站姿。

- PPO 从随机初始化的策略和价值网络开始，用裁剪 PPO 和 GAE 训练。奖励覆盖蓄力、起跳、空中球拍对准、前挥、拍面方向、落地和稳定性。PPO 不使用示范。
- AMP 使用同样的 PPO 更新和任务奖励，额外加入权重 0.24 的对抗式动作风格奖励。参考来自程序生成的关节样条，经过 PhysX 筛选得到 26 条跳杀序列，共 1,872 个相邻帧对。判别器用最小二乘损失、梯度惩罚和经验回放训练。参考数据没有使用动捕、项目策略轨迹或测试发球，评测时仅执行策略网络。
- 两条策略的随机种子为 78131，初始张量一致。每条策略使用 1,024 个并行环境，450 次更新，每回合 72 步，共 460,800 个训练回合、33,177,600 个控制步。每 15 轮进行确定性验证。正式结果统一使用第 450 轮的最终参数。只运行了一个训练种子。
- 训练采用 500 Hz 机器人动力学和 50 Hz 控制，以随机三维截击点和预计击球时刻作为目标。训练奖励未直接模拟羽毛球碰撞、飞行过网和落点。正式评测在完整羽毛球仿真中独立判分。这里复现的是两种算法在本任务和给定训练预算下的效果。

Ours 和零偏移参考沿用原评测。Ours 使用学习式移动、动态衔接、专家策略和额外恢复控制。与 Ours 的差距同时受移动、衔接、跳杀和恢复影响。A 区初始偏移最小，适合检查对移动依赖较低时的跳杀表现。

## 统一评测

FIXED128 的 128 个发球分别在 A、B、C1、C2 四区各执行一次，每种方法共 512 回合。发球和起步同步，观测延迟 40 ms，PhysX 16 kHz，羽毛球气动长度 4.1 m，启用 Go2 和 PiPER 限幅与电池保护。交接位置误差超过 0.16 m 时中止，仍计入分母。总体列仅合并 A、B、C1 共 384 回合，C2 单列。Ours 的零偏移参考共 128 回合，不参与排名。

- AHR 统计合法腾空拍线触球。TSR 统计达到球侧要求的回合，包含出球方向与速度、实际过网及落入目标区等条件。SRR 统计满足恢复及电池保护条件的回合。CSSR 统计同时通过完整任务和电池保护的回合。四项指标均使用该列的全部回合为分母。
- 严格版要求出球速度至少 5 m/s、向前且竖向速度不高于 −1 m/s。宽松版要求向前且速度至少 4.5 m/s，并采用项目的宽松恢复判据。两版来自相同逐球记录。
- 总体列给出 CSSR 的 Wilson 95% 区间。按试次编号、发球、分区、起点、偏移和飞行时间配对，使用双侧精确 McNemar 检验。相同发球在各区重复，统计未按发球聚类，也不反映训练种子间的变异。

## 证据与复现

[PPO 逐球数据](data/M_ppo_scratch/episodes.json) · [AMP 逐球数据](data/M_amp_scratch/episodes.json) · [训练核验](../../REAL_SHUTTLE/exp1_correct_v2/scratch_jump/training/audit.json) · [验证曲线数据](../../REAL_SHUTTLE/exp1_correct_v2/scratch_jump/training/validation.csv) · [旧版单策略归档](archive_step32b_single/)

评测参数保存在 [PPO](data/contract_args_ppo.txt) 和 [AMP](data/contract_args_amp.txt)。旧版使用 Step 32B 的结果和其他候选方法均不进入当前表格。以下命令使用现有训练目录，检查权重、运行缺失的评测并核验 Table 1。

```bash
cd /home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2
bash scratch_jump/evaluate_final.sh
```

从零重复训练时使用新的空目录保存产物。GPU 并行仿真可能产生微小数值差异。

```bash
cd /home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/scratch_jump
/home/autodrive/Isaac/env_isaaclab/bin/python -u train.py --output training_repeat --headless
/home/autodrive/Isaac/env_isaaclab/bin/python verify_training.py training_repeat
```
