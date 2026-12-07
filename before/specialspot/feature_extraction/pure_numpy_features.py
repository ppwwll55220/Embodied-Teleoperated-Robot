import time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# 预计算 0~255 每个字节中二进制 '1' 的个数，用于纯 NumPy 极速计算汉明距离
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_grayscale_vga(path: str, size=(640, 480)) -> np.ndarray:
    """使用 Pillow 读取图像并统一转换为 VGA (640x480) 灰度图"""
    img = Image.open(path).convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float64)


def gaussian_blur_5x5(img: np.ndarray) -> np.ndarray:
    """纯 NumPy 向量化 5x5 高斯滤波（近似 sigma=1.0）"""
    kernel_1d = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    padded = np.pad(img, 2, mode="edge")

    # 水平方向一维卷积
    temp = (
        kernel_1d[0] * padded[:, 0:-4]
        + kernel_1d[1] * padded[:, 1:-3]
        + kernel_1d[2] * padded[:, 2:-2]
        + kernel_1d[3] * padded[:, 3:-1]
        + kernel_1d[4] * padded[:, 4:]
    )
    # 垂直方向一维卷积
    blurred = (
        kernel_1d[0] * temp[0:-4, :]
        + kernel_1d[1] * temp[1:-3, :]
        + kernel_1d[2] * temp[2:-2, :]
        + kernel_1d[3] * temp[3:-1, :]
        + kernel_1d[4] * temp[4:, :]
    )
    return blurred


def box_filter_5x5(mat: np.ndarray) -> np.ndarray:
    """纯 NumPy 向量化 5x5 窗口求和，用于结构张量平滑"""
    padded = np.pad(mat, 2, mode="edge")
    horiz = (
        padded[:, 0:-4] + padded[:, 1:-3] + padded[:, 2:-2] + padded[:, 3:-1] + padded[:, 4:]
    )
    vert = (
        horiz[0:-4, :] + horiz[1:-3, :] + horiz[2:-2, :] + horiz[3:-1, :] + horiz[4:, :]
    )
    return vert


def compute_sharpness_laplacian(img: np.ndarray) -> float:
    """质量门控：纯 NumPy 计算二阶拉普拉斯方差，检测图像模糊度"""
    lap = (
        img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:] - 4.0 * img[1:-1, 1:-1]
    )
    return float(np.var(lap))


def detect_subpixel_uniform_corners(img_gray: np.ndarray,
                                    grid_cols: int = 8,
                                    grid_rows: int = 6,
                                    max_per_cell: int = 20,
                                    border_margin: int = 20):
    """
    Shi-Tomasi 结构张量角点检测 + 5x5 NMS + 网格均匀化 + 二维抛物面亚像素精定位
    """
    h, w = img_gray.shape
    smooth = gaussian_blur_5x5(img_gray)

    # 1. 计算图像梯度 Ix, Iy
    Ix = np.zeros_like(smooth)
    Iy = np.zeros_like(smooth)
    Ix[:, 1:-1] = 0.5 * (smooth[:, 2:] - smooth[:, :-2])
    Iy[1:-1, :] = 0.5 * (smooth[2:, :] - smooth[:-2, :])

    # 2. 计算结构张量分量并在 5x5 窗口内积分
    Ixx = box_filter_5x5(Ix * Ix)
    Iyy = box_filter_5x5(Iy * Iy)
    Ixy = box_filter_5x5(Ix * Iy)

    # 3. 解析求解最小特征值 lambda_min（Shi-Tomasi 角点响应）
    trace = Ixx + Iyy
    det_term = np.sqrt(np.maximum((Ixx - Iyy) ** 2 + 4.0 * (Ixy ** 2), 0.0))
    response = 0.5 * (trace - det_term)

    # 屏蔽边缘区域（保证后续 r=15 描述子采样不越界）
    response[:border_margin, :] = 0.0
    response[-border_margin:, :] = 0.0
    response[:, :border_margin] = 0.0
    response[:, -border_margin:] = 0.0

    # 4. 5x5 局部非极大值抑制 (NMS)
    thresh = 0.01 * np.max(response)
    if thresh <= 1e-6:
        return np.empty((0, 2)), np.empty((0,)), smooth

    local_max = np.ones_like(response, dtype=bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(np.roll(response, dy, axis=0), dx, axis=1)
            local_max &= (response >= shifted)

    cand_v, cand_u = np.where(local_max & (response > thresh))
    cand_scores = response[cand_v, cand_u]

    # 5. 网格均匀化分桶 (8x6 网格)
    cell_w = w / grid_cols
    cell_h = h / grid_rows
    buckets = [[[] for _ in range(grid_cols)] for _ in range(grid_rows)]

    for u, v, score in zip(cand_u, cand_v, cand_scores):
        c = min(int(u // cell_w), grid_cols - 1)
        r = min(int(v // cell_h), grid_rows - 1)
        buckets[r][c].append((score, u, v))

    selected_int_pts = []
    selected_scores = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            items = sorted(buckets[r][c], key=lambda x: x[0], reverse=True)
            for score, u, v in items[:max_per_cell]:
                selected_int_pts.append((u, v))
                selected_scores.append(score)

    # 6. 二维二次曲面拟合亚像素精定位 (3x3 邻域)
    subpix_pts = []
    for u, v in selected_int_pts:
        patch = response[v - 1: v + 2, u - 1: u + 2]
        # 二阶导数与一阶导数近似
        dxx = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
        dyy = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
        dxy = 0.25 * (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0])
        dx = 0.5 * (patch[1, 2] - patch[1, 0])
        dy = 0.5 * (patch[2, 1] - patch[0, 1])

        H = np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64)
        det_H = dxx * dyy - dxy * dxy
        if abs(det_H) > 1e-9:
            offset = -np.linalg.inv(H) @ np.array([dx, dy])
            # 偏移量限制在 [-0.5, 0.5] 像素内，防止奇异点发散
            if abs(offset[0]) <= 0.5 and abs(offset[1]) <= 0.5:
                subpix_pts.append([u + offset[0], v + offset[1]])
                continue
        subpix_pts.append([float(u), float(v)])

    return np.array(subpix_pts, dtype=np.float64), np.array(selected_scores), smooth


def generate_brief_pattern(n_pairs: int = 256, patch_radius: int = 12, seed: int = 42):
    """生成固定随机种子的高斯分布 BRIEF 采样点对"""
    rng = np.random.default_rng(seed)
    sigma = patch_radius / 2.5
    p = np.clip(rng.normal(0.0, sigma, (n_pairs, 2)), -patch_radius, patch_radius)
    q = np.clip(rng.normal(0.0, sigma, (n_pairs, 2)), -patch_radius, patch_radius)
    return p, q


def compute_steered_rbrief(smooth_img: np.ndarray, pts: np.ndarray, patch_radius: int = 15):
    """
    计算灰度质心主方向 + 旋转不变 256-bit rBRIEF 二进制描述子（输出 N x 32 uint8 数组）
    """
    N = len(pts)
    if N == 0:
        return np.empty((0, 32), dtype=np.uint8), np.empty((0,))

    # 预生成圆形邻域坐标偏移网格（用于计算灰度质心矩 m10, m01）
    grid_range = np.arange(-patch_radius, patch_radius + 1)
    gx, gy = np.meshgrid(grid_range, grid_range)
    circle_mask = (gx ** 2 + gy ** 2) <= (patch_radius ** 2)
    cx_offsets = gx[circle_mask]
    cy_offsets = gy[circle_mask]

    pattern_p, pattern_q = generate_brief_pattern(n_pairs=256, patch_radius=12)
    descriptors = np.zeros((N, 32), dtype=np.uint8)
    orientations = np.zeros(N, dtype=np.float64)

    for i, (u, v) in enumerate(pts):
        ui, vi = int(round(u)), int(round(v))

        # 1. 灰度质心法求特征点主方向 theta
        intensities = smooth_img[vi + cy_offsets, ui + cx_offsets]
        m10 = np.sum(cx_offsets * intensities)
        m01 = np.sum(cy_offsets * intensities)
        theta = np.arctan2(m01, m10)
        orientations[i] = theta

        # 2. 按主方向旋转 256 对采样坐标
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)

        rot_p = np.round(pattern_p @ R.T).astype(int)
        rot_q = np.round(pattern_q @ R.T).astype(int)

        val_p = smooth_img[vi + rot_p[:, 1], ui + rot_p[:, 0]]
        val_q = smooth_img[vi + rot_q[:, 1], ui + rot_q[:, 0]]

        # 3. 比较灰度大小生成 256 位二进制串，并打包为 32 个 uint8 字节
        bits = (val_p < val_q).astype(np.uint8)
        descriptors[i] = np.packbits(bits)

    return descriptors, orientations


def match_binary_descriptors_strict(pts1: np.ndarray, des1: np.ndarray,
                                    pts2: np.ndarray, des2: np.ndarray,
                                    ratio_thresh: float = 0.65,
                                    max_hamming: int = 55):
    """
    纯 NumPy 向量化汉明距离匹配 + Lowe's Ratio Test (PDF 7 Slide 26) + 双向交叉验证
    """
    if len(pts1) < 2 or len(pts2) < 2:
        return np.empty((0, 2)), np.empty((0, 2))

    # 1. 计算 N1 x N2 pairwise 汉明距离矩阵（按位异或 + LUT 查表求和）
    xor_mat = np.bitwise_xor(des1[:, None, :], des2[None, :, :])  # (N1, N2, 32)
    dist_mat = np.sum(POPCOUNT_LUT[xor_mat], axis=2)              # (N1, N2)

    # 2. 正向 (1 -> 2) 找最近邻 d1 与次近邻 d2，执行 Ratio Test
    sorted_idx_1to2 = np.argsort(dist_mat, axis=1)
    best_j = sorted_idx_1to2[:, 0]
    second_j = sorted_idx_1to2[:, 1]

    d1 = dist_mat[np.arange(len(pts1)), best_j]
    d2 = np.maximum(dist_mat[np.arange(len(pts1)), second_j], 1e-6)

    valid_1to2 = (d1 <= max_hamming) & ((d1 / d2) < ratio_thresh)

    # 3. 反向 (2 -> 1) 交叉验证
    best_i_from_2 = np.argmin(dist_mat, axis=0)

    matched_pts1, matched_pts2 = [], []
    for i in np.where(valid_1to2)[0]:
        j = best_j[i]
        if best_i_from_2[j] == i:
            matched_pts1.append(pts1[i])
            matched_pts2.append(pts2[j])

    return np.array(matched_pts1, dtype=np.float64), np.array(matched_pts2, dtype=np.float64)


def create_synthetic_indoor_pair():
    """若当前目录无实拍图，自动生成带真实单应透视变换与噪点的模拟家居场景测试图"""
    rng = np.random.default_rng(2026)
    H, W = 480, 640
    img1 = np.full((H, W), 210.0, dtype=np.float64)  # 浅色墙壁背景

    # 绘制模拟书桌、显示器、书架等矩形与斜边几何结构
    rects = [
        (80, 140, 260, 360, 60.0),    # 书架轮廓
        (100, 165, 240, 210, 150.0),  # 书架隔层 1
        (100, 235, 240, 280, 140.0),  # 书架隔层 2
        (310, 220, 560, 420, 45.0),   # 书桌与显示器
        (340, 240, 530, 345, 175.0),  # 显示器屏幕
        (390, 360, 490, 405, 95.0),   # 键盘区
    ]
    for x1, y1, x2, y2, val in rects:
        img1[y1:y2, x1:x2] = val

    # 施加小车向右平移并微偏转的 2D 透视变换生成 img2
    H_warp = np.array([
        [1.02, -0.03, -28.0],
        [0.02,  1.01,  -8.0],
        [3e-5, -1e-5,   1.0]
    ], dtype=np.float64)
    H_inv = np.linalg.inv(H_warp)

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ones = np.ones_like(xx)
    coords = np.stack([xx, yy, ones], axis=-1).reshape(-1, 3)
    src_coords = (H_inv @ coords.T).T
    src_x = np.clip(np.round(src_coords[:, 0] / src_coords[:, 2]).astype(int), 0, W - 1)
    src_y = np.clip(np.round(src_coords[:, 1] / src_coords[:, 2]).astype(int), 0, H - 1)
    img2 = img1[src_y, src_x].reshape(H, W)

    # 加入传感器高斯噪声
    img1 = np.clip(img1 + rng.normal(0.0, 3.0, (H, W)), 0, 255)
    img2 = np.clip(img2 + rng.normal(0.0, 3.0, (H, W)), 0, 255)
    return img1, img2


def visualize_matches(img1: np.ndarray, img2: np.ndarray, pts1: np.ndarray, pts2: np.ndarray):
    """使用 Matplotlib 并排绘制亚像素角点与匹配连线"""
    h, w = img1.shape
    canvas = np.hstack([img1, img2])

    plt.figure(figsize=(14, 6))
    plt.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    for (u1, v1), (u2, v2) in zip(pts1, pts2):
        plt.plot([u1, u2 + w], [v1, v2], linewidth=0.9, alpha=0.85)
        plt.scatter([u1, u2 + w], [v1, v2], s=14)

    plt.title(f"Pure NumPy Sub-pixel Shi-Tomasi + Steered rBRIEF Matches: {len(pts1)} pairs")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    try:
        img1 = load_grayscale_vga("img1.jpg")
        img2 = load_grayscale_vga("img2.jpg")
        print("已加载本地实拍图像 img1.jpg 与 img2.jpg")
    except FileNotFoundError:
        print("未检测到 img1.jpg/img2.jpg，自动生成合成室内场景图像进行管道验证...")
        img1, img2 = create_synthetic_indoor_pair()

    t0 = time.perf_counter()

    # 1. 质量门控：模糊度检测
    sharp1 = compute_sharpness_laplacian(img1)
    sharp2 = compute_sharpness_laplacian(img2)
    print(f"图像锐度得分 -> 图1: {sharp1:.1f}, 图2: {sharp2:.1f}")

    # 2. 网格均匀化 + 亚像素角点提取
    pts1_all, _, smooth1 = detect_subpixel_uniform_corners(img1, grid_cols=8, grid_rows=6, max_per_cell=20)
    pts2_all, _, smooth2 = detect_subpixel_uniform_corners(img2, grid_cols=8, grid_rows=6, max_per_cell=20)
    print(f"网格均匀化亚像素角点数 -> 图1: {len(pts1_all)}, 图2: {len(pts2_all)}")

    # 3. 灰度质心定向 + 256-bit rBRIEF 描述子计算
    des1, _ = compute_steered_rbrief(smooth1, pts1_all)
    des2, _ = compute_steered_rbrief(smooth2, pts2_all)

    # 4. 汉明距离匹配 + Ratio Test (0.65) + 双向交叉验证
    pts1_matched, pts2_matched = match_binary_descriptors_strict(
        pts1_all, des1, pts2_all, des2, ratio_thresh=0.65, max_hamming=55
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"最终高纯度匹配对数: {len(pts1_matched)} 对 (总耗时: {elapsed_ms:.1f} ms)")

    # 保存匹配点坐标，直接作为下一关“归一化八点法 + RANSAC”的输入
    np.savez("orb_matches.npz", pts1=pts1_matched, pts2=pts2_matched)
    visualize_matches(img1, img2, pts1_matched, pts2_matched)
