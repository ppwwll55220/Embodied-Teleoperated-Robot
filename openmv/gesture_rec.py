# gesture_rec.py
# 手势识别阶段 2：在检测出手部的基础上计算手指数量并输出 Gesture ID

import sensor
import time
from gesture import find_hand, _val, SKIN_THRESHOLDS, ROI

# 手势定义：
# 1: 单指 / 食指
# 2: 剪刀手 / 两指
# 3: 三指
# 4: 四指
# 5: 张开手掌 (五指)
# 0: 握拳 / 无法明确判定

def count_fingers(img, hand_rect):
    """
    基于手掌几何切片的手指计数算法
    hand_rect: (x, y, w, h)
    """
    rx, ry, rw, rh = hand_rect

    # 手指通常分布在上半部分 (取手部区域高度的 15% ~ 50% 处作为扫描切片)
    finger_zone_y = int(ry + rh * 0.2)
    finger_zone_h = max(int(rh * 0.25), 4)
    scan_roi = (rx, finger_zone_y, rw, finger_zone_h)

    # 局部提取指尖二值化连通块
    finger_blobs = img.find_blobs(
        SKIN_THRESHOLDS,
        roi=scan_roi,
        pixels_threshold=40,   # 细小指头切片
        area_threshold=40,
        merge=True,
        margin=4
    )

    if not finger_blobs:
        # 上半部没有明显指尖分离，且整体很实心 -> 判定为握拳(0)
        return 0

    # 过滤掉过宽的块（手掌连通体）与过窄的噪点
    valid_fingers = 0
    for fb in finger_blobs:
        fw = _val(fb, "w")
        # 单根手指在切片处的宽度通常占手总宽度的 10% ~ 35%
        if 0.08 * rw <= fw <= 0.45 * rw:
            valid_fingers += 1
            # 调试绘制手指候选框
            img.draw_rectangle(_val(fb, "rect"), color=(255, 0, 0))

    # 边界限制在 1 ~ 5
    if valid_fingers > 5:
        valid_fingers = 5

    return valid_fingers
