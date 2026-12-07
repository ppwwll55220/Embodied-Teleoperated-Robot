# Embodied Teleoperated Robot（家用红外遥控与视觉导航机器人）

基于 **KICKPI-K11C（RK3566）+ STM32H743VIT6 + ESP32-S3 + OpenMV H7 Plus** 的家用智能遥控与视觉导航移动机器人工程。

## 系统架构

| 模块 | 硬件平台 | 核心职责 |
| :--- | :--- | :--- |
| **视觉与地图大脑** | KICKPI-K11C（RK3566，2GB/16GB 无桌面 Linux） | UVC 取流、特征提取、3-DOF 位姿估计、稀疏建图与重定位、A\* 导航、云台角解算、电器档案唯一数据源 |
| **实时底盘与安全** | STM32H743VIT6（Keil MDK / CubeMX） | 四轮电机驱动（2×TB6612FNG）、二轴云台（2×TBS-K15）、IMU 姿态采集、ToF 0.3 m 硬件急停、独立 GPIO 心跳安全线 |
| **无线交互与红外** | ESP32-S3（ESP-IDF v5.x） | WiFi、网页 UI 控制与示教入口、带学习功能的红外模块发射与录码控制 |
| **视觉前端** | OpenMV H7 Plus（OV5640） | 图像采集、板载预处理/压缩出图（USB 传输至 K11C） |

## 仓库目录结构

```text
.
├── K11C/                   # KICKPI-K11C (RK3566) 开发板规格书、原理图、机械图与芯片/Linux 文档
├── Robot/                  # STM32H743VIT6 底盘工程（CubeMX + MDK-ARM + 底板引脚分配表）
├── esp32/                  # ESP32-S3 固件工程（ESP-IDF v5.x，含串口流式协议组件 protocol）
├── openmv/                 # OpenMV 脚本（protocol.py 通信协议；legacy_gesture/ 为早期手势实验归档）
├── 供电/                   # 整机系统供电清单（系统供电清单.xlsx）
├── before/                 # 早期视觉学习与实验存档
└── .gitignore              # 忽略 .venv、Keil/ESP-IDF 编译产物等
```

## 开发与协作说明

- **K11C 端开发**：Windows 本地编辑代码，通过局域网 SSH / SCP 同步到 K11C 无桌面 Linux 上运行调试。
- **ESP32-S3 固件**：依赖 ESP-IDF v5.x（`cd esp32 && idf.py build`），已内置 `components/protocol` 串口流式解帧与自测框架。
- **STM32H743 固件**：使用 CubeMX（`Robot/Robot.ioc`）与 Keil MDK-ARM（`Robot/MDK-ARM/Robot.uvprojx`）打开。
