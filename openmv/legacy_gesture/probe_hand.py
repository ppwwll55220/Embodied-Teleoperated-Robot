# 手部检测调试脚本：在 OpenMV IDE 里运行，用来确认能不能稳定框住手
#
# 观察三件事：
#   1. 手在画面里时，绿色框是否稳定跟随
#   2. 手移开后，是否还会误框背景
#   3. fps 是否够用（目标 >= 15）

import sensor
import time

from gesture import find_hand

sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1500)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

last_ms = time.ticks_ms()

while True:
    img = sensor.snapshot()

    now = time.ticks_ms()
    dt = time.ticks_diff(now, last_ms)
    last_ms = now
    fps = 1000.0 / dt if dt > 0 else 0.0

    hand = find_hand(img)
    if hand:
        x, y, w, h, area, density = hand
        img.draw_rectangle((x, y, w, h), color=(0, 255, 0), thickness=2)
        img.draw_cross((x + w // 2, y + h // 2), color=(0, 255, 0), size=8)
        print("hand area=%d density=%.2f aspect=%.2f fps=%.1f" % (
            area, density, w / h, fps))
    else:
        print("no-hand fps=%.1f" % fps)
