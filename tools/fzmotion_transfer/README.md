# FZMotion 动捕接收与测试
这些脚本只接收和检查数据，不向机器人控制通道发送命令。原始 JSON Lines 保留 protobuf 字段，不是项目的 ball_pos 接口。

## 文件
- mocap_probe.py：10 秒 ZMQ 消息计数。
- mocap_decode_probe.py：10 秒 protobuf 解码并显示首末帧。
- mocap_stats_probe.py：20 秒帧号、空标记和接收率统计。
- mocap_raw_receiver.py：完整帧 JSON Lines；支持 --seconds 和 --endpoint。

## 链路
FZMotion 绑定发送端 127.0.0.1:6868 并启动传输。SSH 反向转发将接收端回环 16868 指向发送端回环 6868。
在发送端运行（替换接收端账号与地址并自行认证）：`ssh -N -R 127.0.0.1:16868:127.0.0.1:6868 user@receiver`
隧道需保持运行。探针默认接收端回环 16868；地址可按实际情况调整。

## 依赖与运行
测试环境使用 Python 虚拟环境、PyPI 的 pyzmq 27.3.0 和 protobuf 7.37.1。
解码还需要 LusterFrameStruct_pb2.py，来源：https://github.com/2dianban/FZMotion/blob/main/LusterFrameStruct_pb2.py
上游未显示许可证，故未重分发该文件；按上游许可获取后放在本目录。测试时需设置 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python。
示例：`python -m venv .venv`；`.venv/bin/pip install pyzmq==27.3.0 protobuf==7.37.1`
`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python .venv/bin/python mocap_raw_receiver.py --seconds 5`
运行其他探针时去掉 --seconds 5；探针的运行时间和地址写在脚本中。

## 本次测试记录
10 秒解码 961 帧、错误 0；20 秒统计 1948 帧、错误 0、空标记帧 0，接收约 98.36 Hz，帧号存在跳变。
5 秒原始接收复测输出 479 行。帧号跳变不能单独归因于网络；球标记、单位、坐标系和端到端延迟仍需验证。
数据尚未适配到项目接口，也未进行实体机器人控制。上述结果仅代表当时的测试。
