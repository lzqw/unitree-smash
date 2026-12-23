# IROS 2027 写作提纲与补实验清单

[返回总览](README.md) · [方法和文献](METHOD.md) · [数据审计](EXPERIMENTS.md)

## 英文工作摘要

A quadruped carrying a racket arm must reposition before takeoff, strike a descending shuttlecock during flight, and recover after landing. These phases compete for a limited time budget and share the same floating base. We present QuadSmash, a whole-body system that schedules a running-to-crouch transition from predicted interception time, blends striking policies according to incoming shuttle conditions, and transfers control to a standing gait after release and touchdown. We evaluate the system in 16 kHz rigid-body simulation using 128 fixed incoming serves, each tested in three starting-offset zones up to 0.62 m. The system completes 316 of 384 trials under a strict criterion requiring a downward return and sustained recovery, compared with 82 for jumping without repositioning. A comparison with the uncorrected running policy reveals a trade-off. Mean terminal body height increases from 0.154 to 0.295 m, while strict completions decrease from 325 to 316. A directional sweep further identifies asymmetric failures at the edge of the reachable region. Hardware trials on a Go2 with a PiPER arm demonstrate coordinated jumping and swing timing. Free-flight shuttle returns on hardware remain to be evaluated.

## 建议叙事

开篇用同一次任务的五个时刻说明矛盾。走得更远可以改善起跳位置，却会挤压蹲跳准备时间。更积极地起身可以恢复机身高度，却也可能短时违反稳定标准。论文要量化这种取舍，给出何时值得起跳的条件。

| 正文部分 | 读者应该得到的答案 | 对应图表 |
|---|---|---|
| 引言与相关工作 | 普通击球如何受触球高度限制，负载腾空又带来什么代价 | 图 1 制作同一时钟的移位、起跳、触球、落地、起身序列。真机、仿真分行标明 |
| 问题定义 | 对哪些来球、哪些起点、何种规则作答 | 表 1 载荷、气动、输入可见时间、控制步长、触球几何、恢复标准 |
| 方法 | 不使用未来实测量时怎样调度，各阶段有哪些连续状态 | 图 2 预测时钟、步态修正、交接、空中击球和支撑门控。标明部署与训练专用信息 |
| 系统评测 | 移位跳在哪些起点有效，最先失败的事件是什么 | 表 2 七方法严格、宽松、触地与中止数。[图 3 示意](results.svg)按半径和方位给出分母 |
| 消融与战术 | 哪个组件起作用，跳扣是否以牺牲落点精度换取较短飞行时间 | 表 3 两个析因实验。图 4 同目标命中率及共同命中对的飞行时间与角度分布 |
| 真机与局限 | 哪些动作上过实机，延迟和落点证据是否闭合 | 图 5 关节指令与实测、动捕时间轴、球拍和球轨迹。表 4 逐动作尝试、急停和实球事件数 |

[既有演示发布页](https://github.com/lzqw/unitree-smash/releases/tag/showcase-20261213)提供素材线索。逐个核对视频来自哪一套气动、控制器和初态，保留失败例。不得用历史低阻力视频作为新协议定量试验的可视证据。没有同步实球记录时，图 1 的真机行只画到已实测的阶段。

## 投稿前的实验顺序

以下是建议，未在本次整理中启动训练或驱动硬件。

| 优先级 | 待回答问题 | 最小实验设计 | 主要输出和否证条件 |
|---|---|---|---|
| P0 | 归档能否独立重建每次得分 | 从原始终局恢复拍线、触点、离拍、出球向量、越网、首落点、支撑与恢复时间。统一两策略的犯规字段，附版本与哈希 | 两套评分逐例一致。缺终局事件的指标留空，列不一致清单 |
| P0 | 真机能否完成真实球路 | 先做独立动态标定，再按[实球方案](HARDWARE.md)从可验证接触推进到动态来球；按同一运动模式重复 | 实球分母、空中合格接触、下压出球、网、落点、恢复与干预记录。无 H4 时只报告组件验证 |
| P0 | 学到的交接是否优于简单替代 | 同一负载步态、同一预报、相同允许时间，比较短时插值蹲姿、调优的固定时间交接、当前反馈式交接。保留旧 2 s 组作诊断 | 分区完成率、交接位置与速度、起跳时差。若等时基线持平，收窄特殊桥接的贡献 |
| P1 | 起身和步态修正各承担什么 | 同一权重下做修正开关 × 起身开关四格。其余参数全部相同，保留斜跳参数和远端 C2 | 严格 CSSR、终局高度、四足占比、触地和下一次可动时间。若仅站姿改善，单列为姿态收益 |
| P1 | 时间和俯仰校正是否独立有效 | 0/+24 ms × 0/−0.008 rad 四格，固定来球分布和其他模块。增加专家门控与单策略等预算对照 | 触点位置、出射角、触网、落点、严格 CSSR。保留交互项 |
| P1 | 战术优势能否控制落点后重现 | 对同发球、同起点、同目标箱成对比较。必须报告未命中与仅一方命中。另列两方都命中时的时间差 | 若只有一个目标箱更快，限定任务范围；若命中显著受损，报告速度与精度权衡 |
| P1 | 结果能否推广 | 锁定代码、模型与时延，再用未参与选模的来球、日期和硬件装配。覆盖 ±y、斜向及靠网受限初态。优先独立训练种子 | 按随机种子和来球成组报告区间。共同前缀和镜像不跨训练、调参与最终确认集 |

## 统计与交付约定

- 预先指定严格完整成功为主要终点，原地跳和等时交接为主要对照。窄目标命中率、飞行时间、姿态和能耗为次要终点。避免从若干方法、分区和指标中事后选择最有利的数。
- 成功率使用全部可评价尝试的分母。另列中止、追踪缺失和几何不可行，不能把执行中止追溯改成不可行。给出成对翻转、原始计数和不确定性。若重复同一来球，采用成组分析。按成功筛选的运动学均值仅为条件结果。
- 对真机报告实际控制版本、来球质量、网高、地面、负载和电池状态，预先规定准入与停止条件。保留原始急停和保护记录。仿真的力矩代理量与真机遥测独立成表。
- 附录保留执行条件、参数差分、失分归因、所有距离、模型误差与失败录像。内部证据库有身份和仓库信息，正式提交按 IROS 2027 发布的会务和匿名要求重新核对。
