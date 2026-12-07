# main.py - OpenMV 完整工作固件
import sensor
import time
import machine

from protocol import (
    Parser, build,
    TYPE_GESTURE, TYPE_ACK, TYPE_STATUS, TYPE_SET_MODE, TYPE_QUERY,
    MODE_RUN, MODE_CALIB, ACK_OK
)
from gesture import find_hand
from gesture_rec import count_fingers

# 硬件初始化
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)  # 320x240
sensor.skip_frames(time=1500)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

uart = machine.UART(3, 115200, timeout=0)
parser = Parser()

mode = MODE_RUN
seq = 0

# 滑动窗口滤波（时域防抖）
HISTORY_LEN = 5
gesture_history = []

def filter_gesture(raw_gid):
    gesture_history.append(raw_gid)
    if len(gesture_history) > HISTORY_LEN:
        gesture_history.pop(0)

    # 当窗口内 80% 帧判定一致，且不是未检出时输出稳定手势
    for gid in range(1, 6):
        if gesture_history.count(gid) >= 4:
            return gid
    return 0

last_send_time = time.ticks_ms()

while True:
    # 1. 响应 ESP32 下发的模式控制指令
    n = uart.any()
    if n:
        data = uart.read(n)
        if data:
            for msg_type, payload in parser.feed(data):
                if msg_type == TYPE_SET_MODE:
                    if len(payload) == 1 and payload[0] in (MODE_RUN, MODE_CALIB):
                        mode = payload[0]
                        uart.write(build(TYPE_ACK, bytes([TYPE_SET_MODE, ACK_OK, mode])))
                elif msg_type == TYPE_QUERY:
                    uart.write(build(TYPE_STATUS, bytes([mode, 15, 0])))

    # 2. 图像采样与处理
    img = sensor.snapshot()
    hand = find_hand(img)

    current_stable_gid = 0
    if hand:
        x, y, w, h, area, density = hand
        img.draw_rectangle((x, y, w, h), color=(0, 255, 0))

        # 提取手指
        raw_gid = count_fingers(img, (x, y, w, h))
        current_stable_gid = filter_gesture(raw_gid)

        # 调试输出：手指个数 / 稳定手势 / 密度 / 宽高比 / 面积 / 手部框
        print("fingers=%d stable=%d density=%.2f aspect=%.2f area=%d rect=(%d,%d,%d,%d)" % (
            raw_gid, current_stable_gid, density, w / h, area, x, y, w, h))
    else:
        filter_gesture(0)
        print("no-hand")

    # 3. 按照通信协议上报手势
    now = time.ticks_ms()
    send_interval = 150 if mode == MODE_CALIB else 350 # 录入模式响应更敏捷

    if current_stable_gid > 0 and time.ticks_diff(now, last_send_time) >= send_interval:
        last_send_time = now
        seq = (seq + 1) & 0xFF
        # 发送协议: TYPE_GESTURE (0x10), payload: [GID, CONFIDENCE=90, SEQ]
        uart.write(build(TYPE_GESTURE, bytes([current_stable_gid, 90, seq])))
