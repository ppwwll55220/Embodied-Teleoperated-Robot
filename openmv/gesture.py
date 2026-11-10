# 手势识别：手部区域检测（第 1 步）
#
# 只负责在画面里找出手，不做指头计数。
# 对外暴露纯函数，不包含死循环，便于在 IDE 里单独验证。

# 肤色 LAB 阈值。复杂背景下这是唯一需要现场调的量：
# OpenMV IDE -> 工具 -> 机器视觉 -> 阈值编辑器，框选手掌后取范围。
SKIN_THRESHOLDS = [
    (28, 78, 8, 45, 5, 45),
]

MIN_PIXELS = 2500    # 小于此面积视为噪点
MAX_PIXELS = 90000   # 大于此面积视为背景（墙面、桌面）
MIN_DENSITY = 0.45   # 区域填充率，手指张开时会下降
MIN_ASPECT = 0.35    # 宽高比下限
MAX_ASPECT = 2.2     # 宽高比上限

# 只关注画面中部，抑制四周背景。None 表示全画面。
ROI = (20, 20, 280, 200)


def _pick_largest(blobs):
    best = blobs[0]
    for b in blobs:
        if b.pixels() > best.pixels():
            best = b
    return best


def find_hand(img, thresholds=None, roi=ROI):
    """返回最大的手部色块；找不到返回 None"""
    blobs = img.find_blobs(
        thresholds if thresholds else SKIN_THRESHOLDS,
        pixels_threshold=MIN_PIXELS,
        area_threshold=MIN_PIXELS,
        merge=True,
        margin=8,
        roi=roi,
    )
    if not blobs:
        return None

    best = _pick_largest(blobs)
    if best.pixels() > MAX_PIXELS:
        return None
    if best.h() == 0:
        return None
    if best.density() < MIN_DENSITY:
        return None

    aspect = best.w() / best.h()
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
        return None

    return best
