# 离线复核与证据索引

[返回总览](README.md)

## 从当前分支复算

在仓库根目录执行以下命令。需要 Python 3.10 及以上和标准库，保留默认断言，不需要 GPU、Isaac、外网或机器人。脚本覆盖本目录生成的统计表和 SVG，不会写入实验原始目录。

```bash
python3 -B docs/iros2027/audit.py
python3 -B docs/iros2027/figure.py
git diff -- docs/iros2027
```

1. [audit.py](audit.py)从[主实验数据](../../EXP-paper/EXP1_correct/data)读取七组、中心与极坐标试验，逐项检查 512 个不同的来球编号和分区组合、记录的起点坐标与飞行时间一致性。计数来自各方法的终局标记，未复演动力学。仅验证所列键相等，不保证底层每个环境状态相同。
2. [comparison.csv](data/comparison.csv)逐区给出各项成功和风险事件数。[case_changes.csv](data/case_changes.csv)保留原始 Step 32B 与完整方案的逐例结果。用后者减前者，按相同来球保留三个偏移，在来球 A/B 面板内各有放回抽 64 个编号。10,000 次，伪随机种子 20261223，取排序后第 250、9,750 项作描述性区间。[paired.csv](data/paired.csv)单位为百分点，只反映当前来球组合变化，未覆盖训练种子、场地或调参不确定性。
3. [figure.py](figure.py)重建 [SVG](results.svg) 和[角度表](data/directions.csv)。[半径表](data/polar.csv)仅汇总未被几何屏蔽的格点。按同一半径比较对侧时保持 32 条记录为分母。
4. [extract.py](extract.py)用于刷新快照。若本地 Git 已有真机分支对象，单独运行只重建 [hardware.csv](data/hardware.csv)，逐条链接原始摘要并保存 SHA-256。若还拥有工作站上的 EXP-paper 与标定复核文件，可把它们共同的父目录作为唯一参数，同时更新 Step 32C、同目标实验和标定摘录。刷新后应重新核对正文计数和状态，不能将不同日期快照拼接。普通读者无须执行此步骤。

## 源码与数据版本

| 来源 | 本包使用范围 |
|---|---|
| [5303c488](https://github.com/lzqw/unitree-smash/tree/5303c48828891f13e225002ca1b7ff7ec24e53ec/EXP-paper/EXP1_correct) | 七组主表、极坐标、[运行脚本](../../REAL_SHUTTLE/exp1_correct/run_exp1_correct_suite.sh)和[原始气动消融](../../REAL_SHUTTLE/exp1_results/exp1_ablation.csv) |
| [7b602b8f](https://github.com/lzqw/unitree-smash/tree/7b602b8fc09e544b4117c773f46e60089b3425d4/experiments/E2_clean_move_highjump_c5) | 负载模型、交接与空中控制历史实现 |
| [858461a7](https://github.com/lzqw/unitree-smash/tree/858461a7754544898dfb34c74e50ab5382ff12ff/EXP-paper/REAL_SHUTTLE/EXP.2) | 同来球普通击球与跳扣，时间扫描。使用原表和[原统计脚本](https://github.com/lzqw/unitree-smash/blob/858461a7754544898dfb34c74e50ab5382ff12ff/REAL_SHUTTLE/paper_scripts/generate_exp2_real_table.py) |
| [8100f634](https://github.com/lzqw/unitree-smash/tree/8100f634b61f09f9c15c9ad5f0ae08923eb73d95/reports/supermimic_recovery_20261126) | 早期 Approach、Recovery 训练及误差诊断，来自另一条研究分支 |
| [d207cbd](https://github.com/lzqw/unitree-smash/tree/d207cbd547255db00b9e179779df81ad504ced2f/sim2real_test/live_logs/fzmotion_calib) 与 [73e05aae](https://github.com/lzqw/unitree-smash/tree/73e05aaedd44574c8fe18d598cd87148598fbdde/sim2real_test) | 实机、标定、同步和控制器。标定复核摘录保留原文件哈希，未发布新的完整动捕轨迹 |
| 工作站 12 月 23 日的[原输入哈希](data/sources.json) | [Step 32C 汇总](data/step32c.json)、[逐例](data/step32c.csv)、[共同目标协议](data/target_protocol.json)、[已完成分组](data/targets.csv)、[标定复核](data/calibration.json)。原输入哈希指向提取前的完整源文件，和精简 CSV 的哈希不同 |

真机同步代码的脱机检查在 73e05aae 目录执行，命令为 `python3 -B -m pytest -q -p no:cacheprovider sim2real_test/tests/test_p0_unified_calib_and_latency.py`。结果为 4 passed。测试覆盖已有实现约定，不代表新的物理试验。

复现完整 PhysX 试验仍需要外部工作树、执行资产、检查点和特定运行环境。原脚本含工作站路径，重跑前应冻结完整依赖、启动命令和权重哈希。本包提供从已保存的试验明细复算论文表图所需的输入，不承诺仅靠本分支就能重新训练或还原所有仿真。
