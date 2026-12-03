# PiPER 羽毛球拍快拆连接器 R2.1 · 可直接切片试配打印包

本版为 **R2.1 修复版**（在 R2 燕尾快拆结构基础上，已修复 `LowerJaw` 左后方 M3 螺孔/六角窝被防脱带耳堵死、`Adapter` 燕尾槽底板仅 `0.34 mm` 悬空薄壁，并优化了止挡-销孔对齐与支承壁厚）。

- **一键下载打印包（含 5 个验证通过的 STL + 6 个 STEP + 源码 + 装配说明）**：[`PiPER_Racket_Fixture_R2_1_Print.zip`](./PiPER_Racket_Fixture_R2_1_Print.zip)
- **装配与五金清单**：[`装配说明.txt`](./装配说明.txt)
- **参数化 CAD 源码**（支持实测八角拍柄后重生成软衬）：[`source/build_parts.py`](./source/build_parts.py)

## 打印清单（单位：mm，缩放 100%，各 1 件）

| 文件 | 推荐材料 | 体积 | 切片要点 |
| :--- | :--- | ---: | :--- |
| `print/Adapter.stl` | PETG / PA-CF（挥拍最终建议 6061 铝 CNC） | `16.31 cm³` | 已倒置（台肩朝上），在 `Z=8.5 mm` 处开树状支撑 |
| `print/LowerJaw.stl` | PETG / PA-CF | `14.31 cm³` | 燕尾底着床，四只 M3 安装耳下方开树状支撑 |
| `print/Cap.stl` | PETG / PA-CF | `10.06 cm³` | 分型面着床，基本免支撑 |
| `print/LowerLiner.stl` | TPU 95A | `3.88 cm³` | 竖立 50 mm 打印，**务必加 `≥ 8 mm` Brim 并降速** |
| `print/UpperLiner.stl` | TPU 95A | `3.88 cm³` | 同上（**建议先只打这两片软衬试实拍尺寸**） |

> **五金配件**：4× M3 法兰径向螺钉（按实物长度）· 4× M3×16 螺钉 + 4× M3 螺母（建议尼龙防松）· 1× Ø3 mm 防退快拆锁销（有效长度 `≥ 26 mm`）· 1× M4 侧向球头弹簧柱塞。
