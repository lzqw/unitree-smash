# 动捕实验室现场贴球与实时数据链路对接方案（Go2 + PiPER + 羽毛球）

> **适用范围**：Unitree Go2 EDU + Orin NX ExpansionDock + 6061 铝转接盒 + AgileX PiPER + R2.1 快拆夹具 + AXFORCE80 羽毛球拍（保持现有刚性连接方式不变，对应标定模型 `Go2_Piper_measured_calibrated.usda`，总重 `21.485 kg`）。  
> **配套 3D 示意图**（直接本机打开）：
> - 可 360° 交互旋转 3D 网页（Chrome/Edge 直接双击打开）：[`go2_piper_mocap_3d.html`](./go2_piper_mocap_3d.html)
> - 高清真实 CAD 四视图蓝图：[`go2_piper_mocap_3d_blueprint.png`](./go2_piper_mocap_3d_blueprint.png)
> - 实时 UDP 数据链路与联调工具：[`mocap_datalink.py`](./mocap_datalink.py)

---

## 一、现场贴反光球速查表（先照着贴，20 分钟完成）

全场只需建 **2 个刚体（Rigid Body）+ 1 个无标记单点球（Single Marker）**，不要贴满全身。

### 1.1 刚体 1（必贴）：`Go2_Base` —— 5 颗（Ø12–14 mm 硬质反光球，4 + 1 冗余）

以 `Go2/base` 几何中心为原点（`+X` 朝前、`+Y` 朝左、`+Z` 朝上），**5 颗全部贴在 100% 刚性不动的机身/扩展坞/铝盒顶面**（严禁贴到 `X < -128 mm` 的后髋活动区，严禁在后背插 `> 20 mm` 高杆）：

| 编号 | 贴装部位 | 参考坐标 `(X, Y, Z)` mm | 贴装与避碰要点 |
| :---: | :--- | :---: | :--- |
| **G1** | **头部顶壳偏左（前额眉骨）** | `(+245, +22, +86)` | 贴头顶后额白壳；**严禁遮挡正前摄像头与下方 4D LiDAR 扫描窗** |
| **G2** | **右前肩背顶面（扩展坞右前方）** | `(+122, -56, +82)` | 扩展坞前缘在 `X=+69 mm`，此处平直朝上、顶视相机无遮挡，位于右前大腿(`Y=-142 mm`)内侧 |
| **G3** | **6061 铝转接盒左侧偏前上沿（高 Z 点）** | `(+24, +58, +126)` | **最关键高点！** 比背壳高 ~60 mm，彻底打破 5 点共面，极大提升 Roll/Pitch 精度；勿挡侧边电源/CAN 线 |
| **G4** | **右后肩台顶面（扩展坞右侧平直区）** | `(-72, -68, +60)` | Go2 机身宽 194 mm、扩展坞宽 104 mm，两侧各有 ~45 mm 刚性平直肩台；位于后髋之前 |
| **G5** | **Orin 扩展坞左后顶角（矮底座）** | `(-110, +34, +93)` | **严禁后移到 `X < -128 mm` 后髋活动件！** 用矮底座（凸出 ≤20 mm），避开 PiPER 收臂与保护绳挂点 |

> **自检**：任意两球间距 `113–355 mm` 且互不相等（非对称 3D 五边形）；空中即使 PiPER 臂和保护绳同时遮挡 2 颗，剩下 3 颗依然零丢帧锁死 6-DoF。

### 1.2 刚体 2（必贴）：`Racket_Head` —— 4 颗超轻点（Ø4–6 mm 半球或 3M 贴片，总重 `< 2 g`）

**4 颗全部贴在“拍框 + 三通”刚性区**（不要跨碳杆贴到夹具上，避免高速扣球碳杆甩鞭弯曲导致刚体残差暴增），并用极细黑电工胶带/尼龙扎带轻锁边缘防 `>100 g` 离心力甩飞：

| 编号 | 贴装部位（面对正拍面看时钟） | 参考坐标（相对甜区）mm | 贴装要点 |
| :---: | :--- | :---: | :--- |
| **R1** | **拍框 9–10 点钟外缘**（左偏上） | `(0, +96, +42)` | 贴拍框外侧脊（绝不碰拍线） |
| **R2** | **拍框 2–3 点钟外缘**（右偏中） | `(0, -98, +12)` | 与 R1 高度错开 30 mm 打破左右对称；**严禁贴 12 点拍头顶端** |
| **R3** | **拍框 5 点钟外缘**（右下拍喉侧） | `(0, -64, -90)` | 靠近拍喉离心力低、极难甩飞 |
| **R4** | **三通正拍面侧 `+X` 凸起 14 mm** | `(+15, +14, -126)` | **防翻转核心！** 用超轻 EVA 泡棉块把 R4 往正拍面 `+n` 方向垫高 12–15 mm，彻底杜绝拍面正反法向 180° 翻转 |

### 1.3 羽毛球 & 选贴诊断点

- **羽毛球 `Shuttlecock`**：在软木球头圆周对称贴 **3–4 小条超轻 3M 反光贴**（总增重严格 `< 0.25 g`，不要贴羽毛），动捕端以 **单点/无标记质心（Unlabeled / Single Marker）** 追踪，不要建刚体。
- **可选诊断点（默认不用贴）**：
  - `C1`（R2.1 夹具侧面 1 颗单点）：仅离线拆解「夹具滑移 vs 碳杆甩鞭角」时临时加贴。
  - 小腿外侧扁平 3M 贴纸环：仅诊断跳光学复核足端高度用；**严禁在足端/小腿粘凸出硬球**（落地一次必磕飞）。

### 1.4 必做消光 & 10 分钟刚体原点标定

1. **全场消光（第一步就做！）**：用**哑光黑电工/舞台胶带**把 **6061 铝转接盒外露铝面**（避开散热缝）、亮面不锈钢螺钉、R2.1 铝环及反光球底座周围 2 cm 贴黑。把狗放场中转一圈，确认动捕软件画面里**只有 5 + 4 = 9 个干净亮点，无幽灵反光**。
2. **标定 `Go2_Base` 原点（Pivot）**：让狗以 `STAND_READY` 正对球网（`+X`）静止站立，在动捕软件创建刚体 `Go2_Base` 后，将刚体 Pivot 平移到 **Go2 机身几何中心**（前后髋轴中点、左右对称中心、髋轴高度），姿态与场地系对齐归零。验收：静止时动捕 Roll/Pitch 与板载 IMU 差值 **`< 0.5°`**。
3. **标定 `Racket_Head` 原点（Pivot）**：在动捕软件创建刚体 `Racket_Head` 后，将刚体 Pivot 平移到 **拍面甜区几何中心**，并将刚体局部 **`+X` 对齐正拍面法向 `+n`**（`+Z` 沿拍柄指向拍头顶端、`+Y` 指向 9 点方向）。验收：静态 3 个 PiPER 姿态下运行下方 `verify-fk`，误差 **`≤ 5 mm`、法向 `≤ 1.0°`**。

---

## 二、坐标系与实时 UDP 数据链路规范（给动捕实验室 Codex 电脑直接对接）

### 2.1 网络拓扑与端口约定

```
[动捕相机阵列 120-240Hz]
        │  (PoE / 同步盒)
        ▼
[动捕实验室主机 / Codex 电脑]   (运行 Motive/Nokov/Vicon + SDK Bridge)
        │  千兆有线 LAN（强烈建议！如临时用 WiFi 须确保 5GHz 独占且 RTT < 2ms）
        │  UDP 15556 : 全量同步帧 `quadsmash-mocap-frame-v1` (120-240 Hz)
        │  UDP 15555 : （可选自动镜像）旧版 `ball_state` 兼容通道
        ▼
[Go2 实机控制机 (Inspiron 7591 / Orin NX)]
        │  `sim2real_test/mocap/mocap_datalink.py` (MocapUdpReceiver + 时钟同步 + 速度滤波)
        ├─▶ 实时监控 & .npz 录包 (`--mode monitor`)
        ├─▶ 3 姿态甜区 FK 手眼验收 (`--mode verify-fk`)
        └─▶ 100 Hz 实机控制闭环 (`normal_hit_controller.py` / `dual_track_controller.py` / `real_robot_test_runner.py`)
```

### 2.2 统一场地坐标系（`court` 坐标，右手 Z-up，单位：米 `m`）

- **`+X`**：从我方半场正指向球网/对方半场；
- **`+Y`**：面对球网时的左侧（右手定则：`+X × +Y = +Z`）；
- **`+Z`**：竖直向上，场地地板表面为 `Z = 0.000 m`；
- **推荐原点 `(0, 0, 0)`**：位于我方默认待机站位正前方 `0.50 m` 处（即 Go2 默认待机站位 `COURT_HOME_XY = (-0.50, 0.00)`，与 `normal_hit_controller.py` 完全一致）；
- **无需重标动捕房间原点！** 如果动捕房间本身已经标好 L-frame（例如 OptiTrack 默认 Y-up，或 Nokov/Vicon 默认 Z-up 毫米制），只需把原点偏置、航向角和轴系填进 `MocapCoordConfig`（支持 `z_up` / `y_up_optitrack` 与 `m` / `mm` 自动换算），由 `MocapUdpPublisher` 在发送前自动转换到标准 `court` 系！

### 2.3 标准 UDP JSON 协议：`quadsmash-mocap-frame-v1`（默认端口 `15556`）

动捕端每收到一帧相机数据（120–240 Hz），构造如下单个 UTF-8 JSON 数据包（约 450–650 字节，远小于 1472B MTU，不分片零抖动）通过 UDP 发送给控制机 `15556` 端口：

```json
{
  "schema": "quadsmash-mocap-frame-v1",
  "type": "mocap_frame",
  "seq": 1024,
  "frame_id": 58412,
  "mocap_fps": 120.0,
  "t_mocap_s": 486.766667,
  "t_send_epoch_s": 1766474000.123456,
  "coord_frame": "court",
  "go2_base": {
    "valid": true,
    "pos": [-0.5012, 0.0021, 0.3148],
    "quat_wxyz": [0.9999, 0.0012, -0.0085, 0.0031],
    "vel": [0.002, -0.001, 0.000],
    "ang_vel": [0.00, 0.01, 0.00],
    "residual_mm": 0.42,
    "n_markers": 5
  },
  "racket_head": {
    "valid": true,
    "pos": [-0.5940, 0.0018, 1.5462],
    "quat_wxyz": [0.7071, 0.0, 0.0, 0.7071],
    "normal": [0.921, 0.012, -0.389],
    "vel": [0.015, 0.000, -0.008],
    "residual_mm": 0.55,
    "n_markers": 4
  },
  "shuttlecock": {
    "valid": true,
    "pos": [2.8410, -0.0420, 1.9250],
    "vel": [-7.420, 0.110, 2.180],
    "n_candidates": 1
  },
  "clamp_marker": {
    "valid": false,
    "pos": [0.0, 0.0, 0.0]
  }
}
```

**字段容错约定（降低 SDK 接入成本）**：
1. 四元数统一 **`[w, x, y, z]`**（注意 OptiTrack NatNet / Vicon / SciPy 原生常输出 `[x, y, z, w]`，务必在 `MocapUdpPublisher.publish_frame(..., quat_order="xyzw")` 或 SDK 回调里显式指定！）。
2. 如果动捕 SDK 只提供位置不提供速度，`vel` / `ang_vel` 可省略或传 `null` —— `MocapUdpPublisher` 与 `MocapUdpReceiver` 均内置因果低通微分速度估计器（`MocapVelocityEstimator`）自动补齐低延迟速度！
3. `racket_head.normal` 可省略 —— 接收端会自动用 `quat_wxyz` 旋转局部 `+X` 轴 `[1, 0, 0]` 推导拍面法向。
4. **时钟同步**：接收端每 2 秒自动发送 `{"type": "mocap_ping", "seq": k, "t_client_mono_s": ...}` 到动捕端（如开启回包）或直接通过 `ClockSyncTracker` 对齐 `t_mocap_s / t_send_epoch_s` 到本地 `time.monotonic()`，实时监控抖动与时钟残差（目标 `≤ 2.0 ms`）。

---

## 三、给动捕实验室 Codex 电脑的直接指令模板（复制粘贴即可开工）

拉取仓库后，在动捕实验室电脑把下面这段直接发给 Codex，即可快速把你们场地的动捕 SDK 桥接到我们的标准协议：

```text
请先阅读 `sim2real_test/mocap/MOCAP_LAB_SETUP_AND_DATALINK.md` 和 `sim2real_test/mocap/mocap_datalink.py`。

我们的目标是在这台动捕电脑上打通实时数据链路，将本机动捕软件（请先检查本机已安装的动捕软件/SDK，如 OptiTrack NatNet / Nokov Seeker / Vicon DataStream / FZMotion）输出的 3 个实时目标通过 `MocapUdpPublisher` 发往 Go2 控制机的 UDP 15556 端口（协议 `quadsmash-mocap-frame-v1`）：
1. 刚体 `Go2_Base`（位置 + 四元数）
2. 刚体 `Racket_Head`（甜区位置 + 姿态/拍面法向）
3. 无标记单点 `Shuttlecock`（羽毛球软木质心，需自动过滤掉已归属 `Go2_Base`/`Racket_Head` 的点，并支持高度/场地包围盒过滤掉地面反光噪点）

请帮我：
1. 确认本机动捕软件类型、原生坐标系（Z-up 还是 Y-up、单位 m 还是 mm、四元数顺序 xyzw 还是 wxyz）及 SDK 接口；
2. 新建一个桥接脚本 `sim2real_test/mocap/lab_sdk_bridge.py`，直接调用 `sim2real_test/mocap/mocap_datalink.py` 里的 `MocapCoordConfig` 和 `MocapUdpPublisher`（不要重复造协议），支持通过 CLI 参数传入 `--ctrl-host <控制机IP> --port 15556 --mirror-ball-port 15555 --coord-config <json>`；
3. 先用 `--mode mock-pub` 和控制机打通 UDP 连通性与延迟测试，再切到真实动捕 SDK 流进行 4 项现场验收。
```

---

## 四、现场 4 步快速联调与验收命令

### Step 0：先不碰真机和动捕 SDK，30 秒验证两台电脑 UDP 网络链路

- **在 Go2 控制机（接收端）运行**：
  ```bash
  python3 sim2real_test/mocap/mocap_datalink.py --mode monitor --port 15556 --log-npz sim2real_test/live_logs/mocap_link_check.npz
  ```
- **在动捕实验室电脑（发送端）运行**（把 `<CTRL_IP>` 换成控制机 IP）：
  ```bash
  python3 sim2real_test/mocap/mocap_datalink.py --mode mock-pub --host <CTRL_IP> --port 15556 --hz 120 --duration 15
  ```
- **通过标准**：控制机终端显示稳定 `~120 Hz`、丢包率 `< 0.5%`、单帧抖动 `< 2.0 ms`。

### Step 1：真机静站验证 `Go2_Base` 刚体（无运动风险）

- 动捕端启动真实 `lab_sdk_bridge.py` 推流，Go2 进入 `STAND_READY` 静站（不跳不挥拍）。
- **验收标准**：
  - `Go2_Base` 有效率 `100%`（5/5 点可见），单帧残差 `< 1.0 mm`；
  - 动捕 Roll / Pitch 与 Go2 板载 IMU 静态差值 **`< 0.5°`**；
  - 机身平移/旋转手推测试方向与符号完全正确（向前移 `+X` 增、向左移 `+Y` 增、抬高 `+Z` 增）。

### Step 2：3 姿态静态手眼核验 `Racket_Head` vs PiPER 正解（核心！）

- 在控制机运行内置 FK 核验工具（将 PiPER 依次停在正上、前倾、左侧 3 个静态姿态，传入实时/静态 6 轴关节角）：
  ```bash
  # 示例：以 BADMINTON_READY 静态姿态实时比对动捕甜区 vs PiPER 标定正解
  python3 sim2real_test/mocap/mocap_datalink.py --mode verify-fk --port 15556 \
    --q-arm-deg 4.51,68.81,-148.13,-8.97,-60.56,7.75
  ```
- **验收标准**：3 个静态姿态下 `||p_sweet_mocap - p_sweet_fk|| <= 5.0 mm`，拍面法向夹角 `<= 1.0°`。若存在固定系统偏置，微调动捕软件中 `Racket_Head` 的 Pivot 位置/朝向直到达标。

### Step 3：羽毛球抛球追踪与气动阻力 `drag_k` 验真

- 人工或发球机高抛 5 颗贴好 3M 反光贴的羽毛球，用 `--mode monitor --log-npz` 录下轨迹。
- **验收标准**：连续追踪无断帧（有效率 `> 95%`），速度曲线平滑无跳变；可用 `sim2real_test/sim2real_field_diag_runner.py` 的 `fit_shuttle_flight_drag()` 拟合出实测 `drag_k`（标称约 `0.0254 m^-1`）——至此整条 **狗 + 机械臂/球拍 + 羽毛球** 实时动捕数据链路彻底打通，可直接切入 Stage 11 / Track-A / Track-B 实球联调！
