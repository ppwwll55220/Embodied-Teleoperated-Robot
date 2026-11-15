# gesture.py - 优化版：切断指缝粘连 + 抑制人脸误检

# 调高 L_min (28 -> 36) 以滤除指缝阴影和暗部背景，防止多指粘连成一个 blob
SKIN_THRESHOLDS = [
    (36, 82, 10, 42, 8, 42),
]

MIN_PIXELS = 3000    # 稍微提高下限，过滤背景零碎反光
MAX_PIXELS = 65000   # 降低上限：防止手与脸合并后的超大框通过
MIN_DENSITY = 0.35   # 张开五指且指缝分明时 density 会降到 0.38 左右，原先 0.45 会导致五指直接被丢弃返回 no-hand！
MIN_ASPECT = 0.35
MAX_ASPECT = 1.6     # 手掌竖放时宽高比通常 <= 1.4，限制上限可过滤横向大面积背景粘连

# 将 ROI 稍微避开最左侧窗帘反光区 (x 从 20 改为 40)
ROI = (40, 20, 240, 200)


def _val(obj, name):
    v = getattr(obj, name)
    try:
        return v()
    except TypeError:
        return v


def find_hand(img, thresholds=None, roi=ROI):
    """返回 (x, y, w, h, area, density)；找不到返回 None"""
    blobs = img.find_blobs(
        thresholds if thresholds else SKIN_THRESHOLDS,
        pixels_threshold=400,
        area_threshold=400,
        merge=True,
        margin=3,  # 原先是 8，太大会把隔开的手和脸、手和背景强行合并！改为 3
        roi=roi,
    )
    if not blobs:
        return None

    # 挑选符合手部几何比例的最大连通域（而非无脑选全局最大，避免选到背景合并块）
    best = None
    best_area = 0
    for b in blobs:
        area = _val(b, "pixels")
        if area < MIN_PIXELS or area > MAX_PIXELS:
            continue
        x, y, w, h = _val(b, "rect")
        if h == 0:
            continue
        aspect = w / h
        density = _val(b, "density")
        if MIN_ASPECT <= aspect <= MAX_ASPECT and density >= MIN_DENSITY:
            if area > best_area:
                best = b
                best_area = area

    if best is None:
        return None

    x, y, w, h = _val(best, "rect")
    density = _val(best, "density")
    return (x, y, w, h, best_area, density)
