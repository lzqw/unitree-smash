# 羽毛球真人对打数据采集 — 相机机位标准布置与实拍 3D 提取验证

本目录归档面向 **TrackNetV3 + 12 点 3D `solvePnP` + 真实羽球气动阻力 ($\kappa = 0.219\,\text{m}^{-1}$) RK4 反演** 的单机位 / 双机位标准拍摄方案示意图及真实 BWF 比赛视频提取验证图。

---

## 1. 单机位标准布置示意图（后场中轴高位）

![单机位标准布置示意图](./camera_layout_single_cam.png)

- **机位参数**：严格居于球场中轴线 $Y = 0\,\text{m}$，近端底线后撤 $D = 4.5 \sim 6.0\,\text{m}$（二层看台可放宽至 $6 \sim 10\,\text{m}$），高度 $H = 3.5 \sim 4.5\,\text{m}$，下俯角 $16^\circ \sim 22^\circ$，等效 $24 \sim 28\,\text{mm}$ 定焦（禁用鱼眼/防抖）。
- **构图红线**：底线下留 $7\% \sim 10\%$，远端底线明显高于球网白边，画面上方预留 $35\% \sim 40\%$（远端高度 $\ge 5.5\,\text{m}$）防高远球截断。
- **拍摄参数**：`1080p @ 60 fps`（推荐 `120 fps`），手动快门 `1/1000 ~ 1/2000 s`，锁定 `AF/AE/AWB`，开拍前录 10 秒空场用于 12 点 `solvePnP` 标定。

---

## 2. 双机位正交立体 3D 布置示意图（后场 + 侧场）

![双机位正交立体 3D 布置示意图](./camera_layout_dual_cam.png)

- **Cam 1（主视角）**：同单机位，后场中轴高位。
- **Cam 2（侧场正交深度机位）**：球网附近 $X \in [-1.5, 0]\,\text{m}$，双打边线外退 $2.5 \sim 4.0\,\text{m}$（$Y \approx \pm 5.5 \sim 7.0\,\text{m}$），高度 $2.8 \sim 4.0\,\text{m}$，俯角 $15^\circ \sim 22^\circ$，等效 $24 \sim 28\,\text{mm}$ 覆盖全场 $13.4\,\text{m}$。
- **正交三角测量**：两机射线夹角 $70^\circ \sim 90^\circ$，彻底消除单目深度-高度歧义与遮挡，直接输出 `< 2 ~ 4 cm` 真实 3D 轨迹。

---

## 3. 真实 BWF 比赛视频纯像素 3D 提取验证（2019 福州公开赛男单决赛 Rally 3）

| 12 点 3D PnP 标定（`0.90 px` RMSE） | 跳杀纯像素 3D 重投影（`50.6 m/s`, `2.3 px`） |
| :---: | :---: |
| ![12 点标定](./homography_verify_v2.png) | ![跳杀重投影](./overlay_sample_smash_f142.png) |

![4 联图定量验收报告](./bwf_video_extraction_report.png)

---

## 4. 真实 BWF 比赛原片与纯像素 3D 提取可视化叠加视频

| 产出 | 视频文件 | 说明 |
| :--- | :--- | :--- |
| **真实 BWF 原始比赛视频片段** | [bwf_fuzhou2019_rally3_h264.mp4](./bwf_fuzhou2019_rally3_h264.mp4) | 直接下载自 ShuttleSet 源视频（桃田贤斗 vs 周天成 Rally 3，30 s），直观展示标准转播机位 |
| **纯像素 3D 提取可视化叠加视频** | [bwf_fuzhou2019_rally3_extracted_overlay.mp4](./bwf_fuzhou2019_rally3_extracted_overlay.mp4) | 实时叠加球场 3D 线框、双人场地坐标、追踪羽球黄点与 3D RK4 重投影轨迹及速度/球种标签 |
