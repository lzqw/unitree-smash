"""Generate experiment notes and link the exact run after verifying the paired results."""
from pathlib import Path
import json,csv,statistics,re
base=Path(__file__).resolve().parents[1]
out=base.parents[1]/'EXP-paper/EXP1_correct_v2'
def read(p):return json.loads(p.read_text())
audit=read(base/'rally_legal/final/audit.json')
cfg=audit['config']
pair=read(out/'data/rally_paired_amp_vs_ppo.json')['A+B+C1']
counts=list(csv.DictReader((out/'data/rally_jump_counts.csv').open()))
main=[row for row in counts if row['scope']=='A+B+C1']
assert [row['method'] for row in main]==['ppo','amp']
assert audit['initial_observation_hash_matches']==audit['initial_observation_hash_total']
table=read(out/'exp1_paper_all_tables.json')
n=cfg['lanes_per_method']
samples=n*cfg['iterations']
s=f'''# 实验一 Table 1 跳杀基线

[严格版](table1_exp1_zone_strict.pdf) · [宽松版](table1_exp1_zone_relaxed.pdf) · [严格版 CSV](exp1_zone_strict.csv) · [宽松版 CSV](exp1_zone_relaxed.csv)

## 正式结果

每个方法在 FIXED128 的 A、B、C1、C2 四区各测 128 回合。表中总体值按 A+B+C1 共 384 回合计算。C2 单列。交接误差超过 0.16 m 的中止回合保留在分母内。零偏移参考单独统计，不参与排名。

| 方法 | 合法腾空触球 AHR | 严格 TSR | 严格 SRR | 严格 CSSR | 宽松 CSSR |
|---|---:|---:|---:|---:|---:|
'''
for row in table['table1_rows']:
    metrics=' | '.join(f"{row['overall'][key]:.2f}%" for key in ('AHR','TSR_str','SRR_str','CSSR_str','CSSR_rel'))
    s+=f"| {row['html_name']} | {metrics} |\n"
s+='''
AHR 统计合法腾空拍线触球，TSR 统计满足方向、速度、过网、落点等球侧条件的回合。SRR 要求满足恢复、规则和电池保护判定。CSSR 要求完成整个任务。严格评分要求向前出球、竖向速度不高于 −1 m/s 且球速至少 5 m/s。宽松评分要求向前出球且球速至少 4.5 m/s，采用项目的宽松恢复判据。两种评分使用相同的逐球记录。

### 失败环节核查

| 方法 | 进入跳杀 | 中止 | 合格腾空 | 计分器记录触球 | 合法腾空触球 | 过网 | 目标区落地 | 机身越界 | 机身触地 | 数值失败计数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for r in main:
    s+='| '+r['method'].upper()+' | '+' | '.join(r[k] for k in ('handoffs','aborted','qualified_flight_at_100Hz','any_racket_contact','AHR','crossed_net','landed_target','engineering_body_crossing','body_landing','numerical_failures'))+' |\n'
s+=f'''
机身越界指回合有效期间，机身、四肢、机械臂或夹具的碰撞边界超过球网所在平面。若触球前已判罚，后续物理碰撞不计入记录触球。合格腾空按 100 Hz 控制周期记录仿真器的合格飞行标志。接触、过网和落地是单项事件，不能直接代替完整成功。[分区计数](data/rally_jump_counts.csv)和[执行器审计](exp1_hw_audit_1khz_summary.json)可核查失败环节。本实验仅评价仿真表现。

## 训练设计

- 两条跳杀策略均从随机初始化开始，使用同一随机种子 {cfg['seed']}。每个阶段均先训练 PPO，随后训练 AMP。全流程未加载既有项目策略。移动和衔接采用同一套无学习权重的对角小跑与固定时间交接，关闭专家切换、残差、动作修正和附加站立策略。评测在预测击球前 0.788 s 交给单个策略。
- 每种方法使用 {n:,} 个并行环境，{cfg['iterations']} 次更新，共 {samples:,} 个训练回合和 {samples*cfg['actions']:,} 个策略控制步。策略以 50 Hz 输出 72 个关节目标向量，每个向量 18 维。随后用 36 步观察回到默认站姿及落地稳定性。均采用裁剪 PPO 和 GAE，使用相同的网络结构、学习率和探索噪声调度。
- 训练在模拟移动的交接状态开始。从实际执行无权重步态获得的状态池采样，训练与验证分池。两方法共用初始观测、来球目标与时间，{audit['initial_observation_hash_matches']}/{audit['initial_observation_hash_total']} 批哈希一致。训练发球从 TRAIN128 生成，前期缩窄横向及高度范围，逐步恢复全范围。验证采用独立 VAL128 发球。训练、验证和 FIXED128 发球编号互不重叠。
- 训练时在 PhysX 中模拟机器人、羽毛球、球网和场地。接触使用引擎测得的球拍接触力。奖励包括腾空、拍面对准和速度、实际触球后出球方向与速度、过网、落点、落地和持续稳定。训练按 50 Hz 采样与正式评测相同的机器人碰撞边界，对接近或越过网平面施加惩罚，并用越界标记限制触球与得分奖励。正式裁判在每个 16 kHz 子步判罚。AMP 另外使用 {audit['reference_clips']} 段程序化关节样条经仿真筛选的动作，判别器采用相邻帧对、最小二乘损失、梯度惩罚与回放，风格奖励权重 0.24。PPO 不接收参考动作。
- 训练和验证使用分段物理步长。常规段 500 Hz，预计击球附近 2 kHz，核心 80 ms 为 4 kHz，第一阶段最后 10%、第二阶段最后 20% 的更新及每次验证升至 16 kHz。训练使用拍心距离近似区分拍线与边框，采用简化的过网、落点及稳定时间判据。这些代理指标只用于优化和选模，不能作为 Table 1 正式得分。
- 前 260 轮训练触球、飞行、过网落点、机身边界与稳定恢复。根据第一阶段 PPO 在 VAL128 上出球过陡的表现，两种方法各追加相同的 160 轮。各自从本次第 260 轮继续，保留优化器状态，AMP 同时保留判别器和回放。第二阶段按拍面倾角、出球方向、预计到网高度提供连续奖励，重新衰减探索噪声。预计高度只用于训练奖励，过网和目标落地奖励仍然要求发生模拟事件。
- 每 20 轮关闭探索噪声进行验证。综合分为 10 倍完整成功率、4 倍目标落点率、攻击率、过网率、0.30 倍向前出球率、0.15 倍近拍心腾空触球率、0.20 倍恢复率之和，减去 0.15 倍机身触地率。按相同规则在已训练的检查点中选最高分，同分选较晚一轮。PPO 选中第 {audit['methods']['ppo']['selected']} 轮，AMP 选中第 {audit['methods']['amp']['selected']} 轮。两种方法完成相同训练预算后锁定权重。

## 评测与可比性

正式评测从发球启动，使用统一的全程 16 kHz PhysX、40 ms 观测延迟、4.1 m 气动长度、Go2 与 PiPER 执行器限幅、电池保护和原始逐球评分器。按发球、起点、分区等 13 个字段与 Ours 逐球配对。两条基线比较的是相同条件下加入动作先验的效果。Ours 和零偏移参考沿用原评测，Ours 使用学习式移动、动态交接、专家路由和附加恢复控制，未统一重训。与 Ours 的差距还受这些系统差异影响。

总体 CSSR 的置信区间采用 Wilson 95% 区间。[AMP 对 PPO 配对统计](data/rally_paired_amp_vs_ppo.json)及[相对 Ours 的统计](exp1_sim_mcnemar_summary.json)使用双侧精确 McNemar 检验。相同发球跨区重复，统计没有按发球聚类，也未做多重检验校正。每种方法只训练一个种子，结果不反映跨种子不确定性。

## 训练协议修订记录

上一轮带球训练没有约束机器人本体越过网平面。该轮正式评测后，在独立 VAL128 的零偏移诊断回放中，PPO 的 128 个回合都出现了球拍物理接触，全部因机身越界未记有效触球。诊断回放使用 2 kHz，只用于定位问题。两种方法统一加入上述规则后均重新随机初始化，仅复用了无学习权重的交接状态池和程序化参考数据。原计分器保持不变。此前已看到同一 FIXED128 上的失败结果，因此本轮属于修订后的复测。若要独立确认泛化表现，需要额外的未使用测试集。

[上一轮带球训练和评测归档](archive_rally_v1/) · [验证回放日志](../../REAL_SHUTTLE/exp1_correct_v2/rally_jump/run/trace.0005.log)

## 复现与原始记录

[PPO 逐球结果](data/M_ppo_legal/episodes.json) · [AMP 逐球结果](data/M_amp_legal/episodes.json) · [PPO 参数](data/contract_args_ppo_legal.txt) · [AMP 参数](data/contract_args_amp_legal.txt) · [训练核验](../../REAL_SHUTTLE/exp1_correct_v2/rally_legal/final/audit.json) · [验证结果](../../REAL_SHUTTLE/exp1_correct_v2/rally_legal/final/validation.csv) · [第一阶段](../../REAL_SHUTTLE/exp1_correct_v2/rally_legal/train.py) · [第二阶段](../../REAL_SHUTTLE/exp1_correct_v2/rally_legal/finish.py) · [旧版无球训练归档](archive_interception_only/)

在项目脚本目录执行以下命令可复核当前结果。已完成且权重哈希相符的评测会跳过。若要从头训练，在独立副本的空 run 目录中先用 Isaac Lab Python 执行 references.py，再依次执行 train_pair.sh、train_finish.sh、evaluate_final.sh。第一阶段与第二阶段输出分别保存在 run 和 final 目录。

```bash
cd /home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/rally_legal
bash evaluate_final.sh
```
'''
for link in re.findall(r'\]\(([^)]+)\)',s):
    assert (out/link).exists(),link
(out/'table1_protocol.md').write_text(s)
print(s.split('## 训练设计')[0])
