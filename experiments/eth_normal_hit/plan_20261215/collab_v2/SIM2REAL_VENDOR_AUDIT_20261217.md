# Go2 EDU、PiPER 与拓展坞 | 实测接入与厂家核对

2026-12-17 · 上海时间 · C 核验 · 适用对象为 12 月 8 日带拍样机与 R9 对照。只读原始数据，未连接真机。本文留在项目内。

**先做两件事。** 让实际测到的噪声与关节响应进入独立 CPU 对照，把当前训练留作基线。请优先向集成商索取供电接线图和 DC-DC 料号，再向松灵、宇树索取与实物版本匹配的峰值时长、持续能力及降额曲线。**现有资料不能证明可以提高 8 A，也不能证明现有限值足以保护实物。** 关节瞬时速度、整臂持续能力和球能打多远，需分别验证。

## 1. 设备身份与能采用的来源

| 对象 | 本项目能确认的范围 | 厂家公开值及采用边界 |
|---|---|---|
| 松灵 AgileX PiPER | 12 月 8 日报告记录六轴 PiPER、R2.1 夹具和 AXFORCE80。带拍 CAN 记录返回固件 `S-V1.9-0`，`can0`、1 Mbit/s。`hardware_contract.py` 按标准 PiPER 建模。没有铭牌、批次及减速器料号 | [松灵标准款网页](https://global.agilex.ai/products/piper-6-dof-robotic-arm)和[中文手册第 5 节，印刷页 09–10](https://new.agilex.ai/raw/upload/20241017/%EF%BC%88%E5%B7%B2%E5%8E%8B%E7%BC%A9%EF%BC%89%E6%AD%A3-PiPER%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C_%E4%B8%AD%E6%96%87%E7%89%880925_52071.pdf#page=11)列出 4.2 kg、负载 1.5 kg、工作半径 626.75 mm（网页取 626 mm）、重复定位 ±0.1 mm。均为产品规格。挥拍时的允许惯量、速度和冲击不能从静态负载推出。未混用 PiPER-X 等型号 |
| 宇树 Unitree Go2 EDU | 12 月 8 日报告明确 EDU、12 自由度。机身硬件代次、腿驱动器版本、固件、电池型号、BMS 版本未能从所查日志绑定到实机 | [宇树 Go2 官网，EDU 列及脚注 1](https://www.unitree.com/go2/)列含电池约 15 kg、负载约 8 kg（最大约 12 kg）、28–33.6 V、整机最大工作功率约 3000 W。约 45 N·m 指最大关节电机。不能推算跳跃载荷或外设供电能力 |
| 腿部执行器 | R9 髋/大腿 23.7 N·m、30.1 rad/s，小腿 35 N·m、15.7 rad/s，PD 38/1.25 | [宇树官方 Go2 URDF，第 83、121、159 行](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/go2_description/urdf/go2_description.urdf#L83-L159)依次是 23.7/30.1、23.7/30.1、45.43/15.70（N·m、rad/s）。这是模型限值。保留更低的 R9 小腿上限 |
| 计算拓展坞 | 项目资产指向 **Go2 Orin NX 100 TOPS**。0.415 kg 标为 `estimated_spec`，187.09 × 104 × 28.50 mm 来自网格。未核实内存、载板 SKU、接口版本及实称质量 | [宇树 Go2 官网](https://www.unitree.com/go2/)只确认可选 Orin 40–100 TOPS。宇树署名的[产品册转载件，Docking Station 表](https://coredevx.com/site/wp-content/uploads/2024/04/Unitree-Go2-Brochure.pdf#page=7)将 NX 16 GB 与 100 TOPS 对应，列 16–60 V DC。仅作型号和输入范围线索，不能据此认定本机就是 16 GB 或可从坞取电 |
| 电池、安装盒与 24 V 转换板 | 项目安装盒总质量采用 0.600 kg。板、线和连接件约 0.2654 kg 来自减法，旧 0.250 kg 已被覆盖。板卡型号、实接路径、保险丝、线径、插头额定值均未证实 | [宇树 Go2 官网](https://www.unitree.com/go2/)EDU 列为长续航 15000 mAh。[官方电池页](https://www.unitree.com/cn/go2/battery/)另列标准款 8000 mAh、236.8 Wh、额定 29.6 V、充电限制 33.6 V。3.5–9 A 是充电电流。实装电池以标签为准 |

**本地证据。** 下文 `E` 为 `/home/autodrive/LZQW/experiments/eth_normal_hit`，`S` 为 `/home/autodrive/LZQW/unitree_smash_sim2real_test/sim2real_test`。网页按核查日读取，SDK 主分支可能变化，转载件仅供索引。

- `S/reports/20261208_TEST_ENG6_REAL_ROBOT_REPORT.md:3–7,38–45`、`S/hardware_contract.py:71–104`，以及下节元数据第 3–39、67–82、99 行起。项目对 J2/J3 采用从 SDK 到模型的 +2°/−2° 零位换算，同一条轨迹只转换一次。
- `E/assets/measured_weights.json:6–9,19–26,32–46`、`E/assets/Go2_Piper_measured_calibrated.usda:4,18–31,49–52`、`E/assets/build_calibrated_robot_usd.py:293–312`。文件头的 **21.485 kg** 为模型合计。单独称重记录见 really sim2real 会话 `ce523d9d` 第 456 步的 600 g 连接件，覆盖哪些线材还需确认。模型中拍与夹具合计 0.173 kg。整机总重、质心和惯量仍需独立验证，不重复叠加质量。

## 2. 六轴逐项核对

带拍原始数据取自 `S/live_logs/piper_latency_diag/20261208_212902_piper_latency_diag_live_with_racket.npz` 和同名前缀 `_meta.json`。两组均为 `move_mode=1`、命令 100 Hz、日志 200 Hz。按元数据 `is_mit_mode` 和 `trial_idx` 分组，普通 0x00 共 10 段 1900 行，项目称高跟随的 0xAD 共 8 段 1520 行。分别取 `abs(dq_motor_hispd)` 和 `abs(current_a)` 的逐轴最大值。峰值可能不同时出现，不能当作持续上限或相加推算母线电流。

| 轴 | 松灵手册行程 ° | 公开最大速度 °/s（rad/s） | R9 限速 rad/s | 记录速度峰值 普通 / 0xAD rad/s | 电机反馈峰值 普通 / 0xAD A | R9 力矩限值 N·m |
|---|---:|---:|---:|---:|---:|---:|
| J1 | ±154 | 180（3.142） | 3.14 | 1.573 / 2.900 | 0.611 / 1.556 | 30 |
| J2 | 0 至 195 | 195（3.403） | 3.14 | 1.772 / 3.104 | 3.298 / 7.832 | 32 |
| J3 | −175 至 0 | 180（3.142） | 3.14 | 1.728 / 3.282 | 1.770 / 4.343 | 25 |
| J4 | ±106 | 225（3.927） | 3.92 | 0.176 / 0.556 | 0.465 / 0.802 | 12 |
| J5 | ±75 | 225（3.927） | 3.92 | 1.986 / 5.110 | 2.232 / 6.389 | 12 |
| J6 | ±100 | 225（3.927） | 3.92 | 0.162 / 0.632 | 0.264 / 0.621 | 8 |

- **J2 的书面上限高于 R9，但这批记录仅到 3.104 rad/s。** J3/J5 的短时反馈反而高于旧版手册，须确认模式、滤波、瞬时超调及传动侧口径。J4/J6 在这批 0xAD 内单段最大角度跨度仅 2.071°/1.194°。没有足够证据外推六轴带拍能力。R9 的 ±2.65 rad 是策略目标偏移缩放，和实际关节行程、速度不同。
- [松灵高速反馈代码](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v2/feedback/arm_feedback_high_spd.py#L21-L91)与 `S/piper_latency_diag_runner.py:481–511` 对应。记录的 `effort_nm` 与逐轴电流乘 1.18125（J1–3）、0.95844（J4–6）的绝对值最大差小于 2×10⁻¹⁵ N·m。该字段由电流换算，不能作为独立测力证据。R9 的 30/32/25/12/12/8 仍属工程值。
- [松灵固件路由表](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/piper/firmware_reference.md)将 S-V1.8-9 及以上归入 v189。[旧 SDK 控制字段](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v2/transmit/arm_motion_ctrl_2.py#L32-L42)把 0xAD 标为 MIT。保留实际发帧组合，不推断本机采用了单轴力矩控制。`0x473` 速度原码为 0、300×5，[协议代码](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v2/feedback/arm_feedback_current_motor_angle_limit_max_spd.py)支持新固件按 0.01 rad/s 解释。J1 实际能动，首项零值须排查读回完整性。
- `0x47C` 加速度原码为 0、500×5，旧元数据换算成 0.5，现有 `S/piper_latency_diag_runner.py:396–415` 换算成 5.0 rad/s²。[松灵反馈定义](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v2/feedback/arm_feedback_current_motor_max_acc_limit.py)和[设置接口说明](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface.py#L3075-L3092)存在不同单位口径。在收到对应固件的回读解释前，两值都不写入硬上限。

## 3. 供电链路和 8 A

| 测点 | 证据与解释 | 尚缺 |
|---|---|---|
| Go2 电池包及 BMS | 12 月 8 日六个 `S/live_logs/20261208_*stage*.npz` 中 `bms_v_bus` 合并范围 29.485–32.896 V。`S/real_robot_test_runner.py:122–142` 从电芯或总压字段求电压，按电流原数绝对值是否大于 200 判断换算。[宇树消息定义](https://github.com/unitreerobotics/unitree_ros2/blob/master/cyclonedds_ws/src/unitree/unitree_go/msg/BmsState.msg)仅给出字段类型 | 核清电流单位、符号、时间戳、采样保持和版本。不能把电池包电流当作 PiPER 支路电流，也不能从此反推限流点 |
| Go2 背部电源口 → 计算拓展坞 BAT | [宇树 Go2 EDU 手册转载件，二次开发第 7 项](https://www.ghostysky.com/storage/2025/10/GO2EduUserManual.pdf#page=31)标背口 DC 28.8 V 供计算模组 BAT 输入。仅是手册所示连接，实际接线未核实 | 背口稳压与否、持续和短时电流、与其他设备是否共限流、保险丝和低压切断。未查到足以确认本机拓展坞给臂供电的厂家一手依据 |
| 取电点待核 → 24 V DC-DC → PiPER | 本地安装盒说明有 24 V 板。松灵手册标标准 DC 24 V、工作 24–26 V、最大功耗 ≤120 W、综合功耗 ≤40 W。只按 24 V 算术换算，分别相当于 5 A、约 1.67 A | 功率测量时间窗、驱动启停及回灌、板卡输入/输出连续值与峰值时长、接头和线损。不能把 5 A 当成瞬态跳闸点，也不能把机身电源口直接等同于 24 V 臂端 |
| PiPER 内部低速 CAN 电压反馈 | `212902` 文件中 `bus_vol_v` 有 3420 × 6 个字段值，范围 22–26 V，中位数 23 V。低于手册标称工作下界的读数值得优先核实 | 多轴反馈会重复采样，测点、量化和刷新率待查。尚无同步端子测压与 24 V 支路分流记录，不能据此断言欠压或归因于转换板 |

**8 A 的处理。** ETH 窗口论文摘录 `~/.gemini/antigravity/brain/3beec21c-c111-4b32-842b-ae1ae22316a5/scratch/eth_badminton.txt:1232–1243` 的 8 A 对应 ANYmal 的保险丝。`E/plan_20261215/01_MASTER_PLAN.md:62–68` 在本项目采用 8.0 A 规划、8.5 A 仿真验收。`E/config.py:278–284` 的 24 V/10 A 注释与旧 25 A 默认值没有提供本机电源铭牌。按 24 V 乘 8 A 得 192 W，与手册 120 W 的测量口径仍需厂家解释。保留全部限制，不能据此批准部署或突破保护。

R9 以 1 kHz 做指令投影。每轴用目标力矩 `τ` 和速度上界 `U=max(|实际转速|,速度包络)`，以 `Σ[(τ/Km)² + |τ|U]/24` 预估电流，超过预算则调整指令。事后另算 `Σ[(τ/Km)² + max(τ·实际转速,0)]/24`，统计超过 8.5 A 的时间。`Km` 为损耗模型常数，和 SDK 的力矩换算系数用途不同。软件限幅频率不能当作实物过流频率。

证据见 `E/runs/phase2_depth_game/R9_s3_stab_v1/resolved_config.json:17–50,231–248,270–327`、`E/phase2_depth_game/train_phase2_r9.py:75–76,172–177,265–280,304–327`、`E/next_l41/gpu_guards.py:18–24,335–358`。R9 关闭 N-P3O，独立保护仍生效。普通击球与跳扣有不同的腿部保护和臂部投影路径。`E/phase2_depth_game/eval_16khz_handover_v2.py:368–370,386–401` 的臂电流统计只覆盖普通击球分支，不能作为跳扣安全证据。

## 4. 这次实际更新及复核

**D 已交付独立配置，默认关闭。** 此轮只做离线回放和配置副本验证。R9 在跑任务沿用原配置。D 的联络证据在本报告同目录的 `advisor/delivery/eth-sysid-overlay-20261217-v1.receipt.json`（16:55:26 投递，16:55:27 回执，ETH 第 7022/7023 步）。同项数据勘误见 `advisor/delivery/eth-sysid-overlay-20261217-errata1.receipt.json`（17:02:18，第 7046/7047 步）。D 第 7062 步确认修正和取回评审。`advisor/jobs/q-78512cc7a83e74c2ba8089f0/B.json` 状态 DONE，两名只读子评审均完成。B 依据 D 的材料评议，原始文件与回放由 D、C 核对。没有重派训练。

| 数据 | 已在何处使用 | C 复核结果与边界 |
|---|---|---|
| 三姿静态噪声 | R9 基线的角速度和关节位置噪声配置 0.025 rad/s、0.006 rad 保持。对照副本分别设 0.0072、0.00032。独立生成相关噪声序列 | `213415` 实测陀螺标准差均值 0.00700，对照 0.00724 rad/s，差 3.44%。一阶相关系数实测 0.0489、对照 0.191，腿编码器标准差实测 0.000201、候选 0.000320 rad。仅陀螺幅值通过该项阈值，统一关节噪声字段尚未分腿和臂 |
| PiPER 0xAD 响应 | `S/reports/sysid_calibrated_params_0xAD_v2.json:34–58,113–139` 的拟合参数用于独立 CPU 伺服模型。51.6 ms 为候选死时，按 5 ms 采样步长取整至 50 ms。J1/2/3/5 拟合速度 2.3875/2.48/2.9875/3.70 rad/s | `212902` 的 8 段按实际跨幅大于 5° 选轴，逐段、逐激励轴平均 RMSE 为 **1.90°**。J4/6 保持未验证。原 v2 同日 3 个流式留出窗的拍面甜区位置误差 42.08 mm、法向 4.05°、时序 10 ms 来自关节轨迹推算。未验证跨日或真实球落点 |
| Go2 悬空执行器 | 副本用拟合摩擦 0.97 N·m、0.038 N·m·s/rad 替换原随机范围。独立模型使用 13 ms 死时和 10 ms 一阶滞后，保留 35 N·m 小腿限值 | `214708` 左前小腿 12 个频段平均 RMSE **0.63925°**，最大 1.16407°。原 2.38° 作废。2 Hz、Kp=42 时按采集脚本相同窗口拟合，实测滞后 57.31 ms、回放 52.46 ms。这里只能评价悬空单关节，落地、后腿、整机和跌倒率仍需另测 |
| 质量与安全 | 额外质量保持 0，记录实际站姿前后足荷比例 33.11%/66.89%。校核资产，未重写质量和质心 | 站姿数据取决于姿态、控制和地面。没有整机上秤结果。臂 8.0/8.5 A、腿 39.5/42 A、225 N·m 与 30 ms 等原约束没有放宽 |

**勘误及复现。** `S/sim2real_field_diag_runner.py:589–614,773–793,822–835` 用从 0 开始的段号。首版回放错移一段并默认 Kd=0.75。D 已改为第 0–11 段各 300 点，按频率和长度核对，排除第 12 段 400 点摩擦扫描。Kp 为 28/35/42 时按采集脚本分别取 Kd 为 1.2/1.5/1.5。每段去掉前 20 点再求角度 RMSE。C 独立复算得 0.639246°。两组 `6B/6C` 数据分别在 `S/live_logs/test_eng6_sysid/20261208_213415_test_eng6b_static_live.npz` 和 `20261208_214708_test_eng6c_leg_sysid_suspended_live.npz`。

- [D 的配置](../../sim2real_sysid_overlay/sim2real_sysid_overlay_v1.json) · [加载与回退](../../sim2real_sysid_overlay/overlay_runtime.py) · [回放脚本](../../sim2real_sysid_overlay/cpu_replay_verify.py) · [回放结果](../../runs/sim2real_sysid_overlay/cpu_replay_report.json) · [5 项测试](../../tests/sim2real_sysid_overlay/test_sim2real_sysid_overlay.py)。C 关闭 GPU 可见性，用内存副本重跑，5 项均通过，三组计算结果逐字段与 D 修订报告一致。保护差异清单为源码审查，未跑新的保护或击球实验。
- 用 R9 实际配置做序列化比较。`apply_sysid_overlay_to_config` 默认输出与原配置一致。只在副本显式打开后 `robot`、`constraints` 仍相同，`revert_sysid_overlay_on_config` 恢复原副本全部配置值。此结论限核验的 R9 版本。最稳妥的回退是直接丢弃副本，保留原配置。R9、对照 JSON、回放 JSON 的 SHA-256 前 16 位分别为 `1f9a7de25e2fbefd`、`a63bc95c4008ee5f`、`4da8cd265ef18c20`。
- **生产接入仍待验证。** 副本关闭了原随机动作延迟和臂部摩擦，单靠加载配置无法将独立伺服器、分轴噪声或延迟缓冲接入物理子步。先核验实际消费路径、惯量与摩擦是否重复，再用未参与拟合的落地与跨日带拍轨迹比较基线和候选，分别看关节误差、拍面位置、时序、足载、回球纵深、跌倒率及两条路径保护。当前不能宣称已扩大动作空间、降低跌倒率或提高远球能力。

## 5. 可直接转给厂家的问题

请按实际铭牌型号、板卡版本和固件答复，最好提供规格书、测试条件和曲线。铭牌照片可遮序列号与二维码。以下只列待询内容，尚未对外联系。

1. **优先问系统集成商或供电板厂家。** 请给 Go2、计算坞、24 V 转换板、PiPER 的接线图及料号。臂从哪个口取电，与计算坞是否共用限流？给出 DC-DC 输入范围、输出稳压误差、连续功率和 1/10/30/100 ms 峰值、热降额、限流/关断/恢复、反向能量处理、线束和保险丝规格。请说明如何解释 CAN 电压以 23 V 为主、最低 22 V 的现象。
2. **问松灵。** 请确认标准 PiPER 的实际硬件版本与 S-V1.9-0 匹配关系，`MOVE_J + 0xAD` 的控制语义、0x473/0x47C 逐轴回读单位和 J1 首项零值。请给六轴不同载荷、温度与速度下的持续/峰值力矩、加速度、允许惯量、峰值时长和占空比。请说明 120 W 的时间窗、24 V 整臂瞬态/持续输入电流与回灌、反馈电流和电压的测点与换算，以及 J3/J5 短时速度超过表值的适用解释。
3. **问宇树。** 请按 EDU 机身、电池、BMS 和 NX 拓展坞的料号确认背部供电口与拓展坞各口的输入输出定义、共享功率、保险及瞬态曲线。请给不同电量、温度时 BMS 放电/回充保护阈值、延迟与恢复，以及遥测符号、单位、滤波和刷新率。另请提供腿部关节连续/峰值曲线、降额、拓展坞实际质量和质心。
