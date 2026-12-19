# R3 正交 QDD 鞭打腕连接件（Go2 + PiPER `Go2_Piper_QDDWrist_v1`）

本目录包含面向 **Unitree Go2 EDU + AgileX PiPER (6-DoF) + Li-Ning AXFORCE80** 平台设计的 **R3 正交 QDD 鞭打腕关节（19-DoF）** 的 3D 结构演示视频、预览图、USD 物理叠加层以及 PhysX 对比演示视频。

![3D 机械结构预览](./qdd_whip_wrist_3d_preview.png)

## 文件清单

- **`qdd_whip_wrist_3d_showcase.mp4`**：1280×720 HD 3D 机械展示视频（13 s @ 30 fps），包含：
  1. **360° 3D 近景装配展示**（PiPER `link6` 法兰 → 6061-T6 侧装支架 → RS-00/DM-J4310 盘式 QDD 电机 → 碳纤维正交拍柄夹 + TPU 防滑软衬 → AXFORCE80 球拍）；
  2. **3D 爆炸拆解视图**（沿装配轴线展开各紧固与结构件）；
  3. **全拍 `±105°` 零干涉验证与 `24 rad/s` 爆发鞭打演示**。
- **`stage_p3a_a0_vs_a5_qdd_whip.mp4`**：Isaac Sim 1 kHz PhysX 实测对比视频（`A0` 传统刚性直连 18-DoF vs `A5` 正交 QDD 鞭打腕 19-DoF 后场回球对比）。
- **`qdd_whip_wrist_3d_preview.png`**：3D 装配近景高清预览图。
- **`Go2_Piper_QDDWrist_v1.usda`** / **`Go2_Piper_QDDWrist_v1_meta.json`**：Phase 3 无损 USD 物理叠加层与质量/惯量元数据。

## 核心设计规格

| 参数项 | 数值 | 说明 |
|---|---|---|
| 驱动电机等级 | RobStride RS-00 / Damiao DM-J4310 | 24–60 V，Ø57 × L51 mm，定子重 `310 g` |
| 新增自由度 | 1-DoF 正交 `Y` 轴 (`racket_whip_joint`) | 同时垂直于拍杆与拍面法向，补齐 PiPER J6 无法甩腕的短板 |
| 行程 / 速度 / 力矩 | `±105°` / `24 rad/s` (~229 rpm) / `12 N·m` 峰值 | 侧装避让布局，拍柄摆动平面 `Y=+43 mm`，全行程零干涉 |
| 末端质量 | 夹块 `65 g` + AXFORCE80 `88 g` = `153 g` | 甜点距转轴 `r_sweet = 555 mm` |
| 整机总重 | `21.775 kg` | 低于 Go2 EDU `23.0 kg` 额定负载包络 |
| PhysX 拍速增益 | `4.71 → 11.76 m/s` (**2.5×**) | 后场 `-3.5 m` 由下网提升至站立落点 `3.69 m` / 上步 `4.19 m` |
