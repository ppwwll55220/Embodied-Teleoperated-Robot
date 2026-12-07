# M1 链路验证脚本：OpenMV <-> ESP32
#
# 用法：把 protocol.py 与本文件放到 OpenMV 存储卡根目录，运行 link_check.py
# 接线：OpenMV P4(TX) -> ESP32 GPIO16(RX)，P5(RX) <- ESP32 GPIO17(TX)，GND 共地
#
# 本脚本不上摄像头，只验证串口协议与双向模式联动：
#   - 按周期上报合成手势帧（gid 1..5 循环）
#   - 收到 0x20 切换模式后回 ACK，并按新模式调整上报节奏
#   - 收到 0x21 查询后回 0x11 状态帧

import time
import machine

from protocol import (
    Parser,
    build,
    ACK_OK,
    MODE_CALIB,
    MODE_RUN,
    TYPE_ACK,
    TYPE_GESTURE,
    TYPE_QUERY,
    TYPE_SET_MODE,
    TYPE_STATUS,
)

UART_ID = 3
UART_BAUD = 115200
REPORT_PERIOD_RUN = 500
REPORT_PERIOD_CALIB = 100

uart = machine.UART(UART_ID, UART_BAUD, timeout=0)
parser = Parser()

mode = MODE_RUN
seq = 0
err = 0

led = None
try:
    led = machine.LED("LED_BLUE")
except Exception:
    try:
        led = machine.LED(3)
    except Exception:
        led = None


def led_apply():
    if led is None:
        return
    try:
        if mode == MODE_CALIB:
            led.on()
        else:
            led.off()
    except Exception:
        pass


def send(msg_type, payload=b""):
    uart.write(build(msg_type, payload))


def handle_frame(msg_type, payload):
    global mode

    if msg_type == TYPE_SET_MODE:
        if len(payload) != 1:
            send(TYPE_ACK, bytes([TYPE_SET_MODE, 1, mode]))
            return
        new_mode = payload[0]
        if new_mode in (MODE_RUN, MODE_CALIB):
            mode = new_mode
            led_apply()
            send(TYPE_ACK, bytes([TYPE_SET_MODE, ACK_OK, mode]))
            print("[TX] ACK SET_MODE mode=%d" % mode)
        else:
            send(TYPE_ACK, bytes([TYPE_SET_MODE, 1, mode]))
            print("[TX] NAK SET_MODE payload=%d" % new_mode)

    elif msg_type == TYPE_QUERY:
        send(TYPE_STATUS, bytes([mode, 0, err]))
        print("[TX] STATUS mode=%d" % mode)

    else:
        print("[RX] 未知类型 0x%02X len=%d" % (msg_type, len(payload)))


def self_test(rounds=200):
    """本地回环自测：组帧 -> 随机切分解帧"""
    p = Parser()
    ok = 0
    for i in range(rounds):
        payload = bytes([i % 6, 90, i & 0xFF])
        frame = build(TYPE_GESTURE, payload)
        got = []
        step = 1 + (i % 5)
        for k in range(0, len(frame), step):
            got += p.feed(frame[k:k + step])
        if got and got[0][0] == TYPE_GESTURE and got[0][1] == payload:
            ok += 1
    print("SELFTEST %d/%d %s" % (ok, rounds, "PASS" if ok == rounds else "FAIL"))
    return ok == rounds


led_apply()
self_test()

print("link_check 启动: UART%d %d 8N1, mode=%d" % (UART_ID, UART_BAUD, mode))

last_report = time.ticks_ms()

while True:
    n = uart.any()
    if n:
        data = uart.read(n)
        if data:
            for msg_type, payload in parser.feed(data):
                handle_frame(msg_type, payload)

    now = time.ticks_ms()
    period = REPORT_PERIOD_CALIB if mode == MODE_CALIB else REPORT_PERIOD_RUN
    if time.ticks_diff(now, last_report) >= period:
        last_report = now
        seq = (seq + 1) & 0xFF
        gid = 1 + (seq // 2) % 5
        send(TYPE_GESTURE, bytes([gid, 90, seq]))

    if parser.err_sum or parser.err_tail or parser.err_len:
        err = (err + parser.err_sum + parser.err_tail + parser.err_len) & 0xFF
        print("[ERR] sum=%d tail=%d len=%d" % (parser.err_sum, parser.err_tail, parser.err_len))
        parser.err_sum = 0
        parser.err_tail = 0
        parser.err_len = 0
