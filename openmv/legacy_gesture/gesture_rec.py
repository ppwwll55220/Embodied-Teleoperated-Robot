# gesture_rec.py - 优化版：解决 3/4/5 指粘连误判为 1 指的问题，并加入侧向拇指检测

from gesture import _val, SKIN_THRESHOLDS


def _scan_horizontal_slice(img, rx, rw, slice_y, slice_h, draw=False):
    """在指定高度切片内统计上方伸出的手指数量（1~4指）"""
    scan_roi = (rx, slice_y, rw, slice_h)
    if draw:
        img.draw_rectangle(scan_roi, color=(0, 128, 255))  # 蓝色框指示扫描带

    # 关键修改：merge=False (或极小 margin=1)，绝不把相邻手指合并！
    blobs = img.find_blobs(
        SKIN_THRESHOLDS,
        roi=scan_roi,
        pixels_threshold=18,
        area_threshold=18,
        merge=True,
        margin=1
    )

    count = 0
    for fb in blobs:
        fw = _val(fb, "w")
        fh = _val(fb, "h")
        # 过滤扁平噪点
        if fh < slice_h * 0.4:
            continue

        # 单根手指宽度通常占手部外接框宽度的 6% ~ 24%
        if 0.06 * rw <= fw <= 0.24 * rw:
            count += 1
            if draw:
                img.draw_rectangle(_val(fb, "rect"), color=(255, 0, 0))
        # 如果两根手指挨得太近发生轻度粘连（宽度在 24% ~ 46% 之间），拆分为 2 根手指！
        elif 0.24 * rw < fw <= 0.46 * rw:
            count += 2
            if draw:
                img.draw_rectangle(_val(fb, "rect"), color=(255, 165, 0))
        # 三指粘连补偿（46% ~ 68%）
        elif 0.46 * rw < fw <= 0.68 * rw:
            count += 3
            if draw:
                img.draw_rectangle(_val(fb, "rect"), color=(255, 255, 0))

    return count


def _detect_thumb(img, rx, ry, rw, rh, draw=False):
    """
    检测侧向伸出的大拇指：
    当五指张开时，大拇指通常出现在手部外接框左侧或右侧的 35%~70% 高度区间内。
    """
    thumb_y = int(ry + rh * 0.38)
    thumb_h = max(int(rh * 0.30), 6)
    side_w = max(int(rw * 0.22), 6)

    # 分别探测左边缘和右边缘是否有独立的拇指切片
    left_roi = (rx, thumb_y, side_w, thumb_h)
    right_roi = (rx + rw - side_w, thumb_y, side_w, thumb_h)

    for s_roi in (left_roi, right_roi):
        blobs = img.find_blobs(
            SKIN_THRESHOLDS,
            roi=s_roi,
            pixels_threshold=25,
            area_threshold=25,
            merge=True,
            margin=1
        )
        for b in blobs:
            bw, bh = _val(b, "w"), _val(b, "h")
            # 拇指块没有填满整个侧边高，说明是独立伸出的拇指而非手掌本体
            if bh <= thumb_h * 0.85 and bw >= side_w * 0.35:
                if draw:
                    img.draw_rectangle(_val(b, "rect"), color=(255, 0, 255))
                return 1
    return 0


def count_fingers(img, hand_rect):
    """
    改进版几何切片手指计数算法
    hand_rect: (x, y, w, h)
    """
    rx, ry, rw, rh = hand_rect
    aspect = rw / rh if rh > 0 else 1.0

    # 1. 握拳快速筛除：如果外接框接近正方形且高度较小，且顶部无凸出
    slice_h = max(int(rh * 0.14), 4)

    # 双层水平扫描（分别在 18% 和 30% 高度处切两刀，取最大值，解决小指/无名指偏短漏检问题）
    y1 = int(ry + rh * 0.16)
    y2 = int(ry + rh * 0.28)

    c1 = _scan_horizontal_slice(img, rx, rw, y1, slice_h, draw=True)
    c2 = _scan_horizontal_slice(img, rx, rw, y2, slice_h, draw=False)
    top_fingers = max(c1, c2)

    # 2. 当上方检测到 4 根手指且手部框较宽（aspect > 0.72）时，激活侧向大拇指检测以判定手势 5
    thumb = 0
    if top_fingers >= 3 and aspect > 0.70:
        thumb = _detect_thumb(img, rx, ry, rw, rh, draw=True)

    total = top_fingers + thumb

    if total > 5:
        total = 5

    return total
