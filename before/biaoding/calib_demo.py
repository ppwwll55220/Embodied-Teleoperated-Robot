import numpy as np

# ==========================================
# 1. 基础几何工具：罗德里格斯公式与投影模型
# ==========================================
def rodrigues_vec_to_mat(rvec):
    """3维旋转向量 -> 3x3 正交旋转矩阵"""
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    K_cross = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0]
    ])
    return np.eye(3) + np.sin(theta) * K_cross + (1.0 - np.cos(theta)) * (K_cross @ K_cross)

def rodrigues_mat_to_vec(R):
    """3x3 正交旋转矩阵 -> 3维旋转向量"""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-12:
        return np.zeros(3)
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ]) / (2.0 * np.sin(theta))
    return axis * theta

def project_points(pts_3d, fx, fy, u0, v0, k1, k2, rvec, tvec):
    """完整的四步非线性相机成像投影模型"""
    R = rodrigues_vec_to_mat(rvec)
    # 1. 世界坐标系 -> 相机坐标系
    pts_cam = (R @ pts_3d.T).T + tvec
    # 2. 透视投影 -> 归一化成像平面 (Zc = 1)
    xn = pts_cam[:, 0] / pts_cam[:, 2]
    yn = pts_cam[:, 1] / pts_cam[:, 2]
    # 3. 施加径向畸变
    r2 = xn**2 + yn**2
    factor = 1.0 + k1 * r2 + k2 * (r2**2)
    xd = xn * factor
    yd = yn * factor
    # 4. 内参映射 -> 像素坐标
    u = fx * xd + u0
    v = fy * yd + v0
    return np.column_stack([u, v])

# ==========================================
# 2. 归一化 DLT 求解投影矩阵 P
# ==========================================
def normalize_points_2d(pts_2d):
    mean = np.mean(pts_2d, axis=0)
    shifted = pts_2d - mean
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))
    scale = np.sqrt(2.0) / mean_dist
    T = np.array([
        [scale, 0.0, -scale * mean[0]],
        [0.0, scale, -scale * mean[1]],
        [0.0, 0.0, 1.0]
    ])
    pts_h = np.column_stack([pts_2d, np.ones(len(pts_2d))])
    pts_norm = (T @ pts_h.T).T
    return pts_norm[:, :2], T

def normalize_points_3d(pts_3d):
    mean = np.mean(pts_3d, axis=0)
    shifted = pts_3d - mean
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))
    scale = np.sqrt(3.0) / mean_dist
    T = np.array([
        [scale, 0.0, 0.0, -scale * mean[0]],
        [0.0, scale, 0.0, -scale * mean[1]],
        [0.0, 0.0, scale, -scale * mean[2]],
        [0.0, 0.0, 0.0, 1.0]
    ])
    pts_h = np.column_stack([pts_3d, np.ones(len(pts_3d))])
    pts_norm = (T @ pts_h.T).T
    return pts_norm[:, :3], T

def solve_dlt(pts_3d, pts_2d):
    """Hartley 归一化 + SVD + 手性符号检查"""
    pts_2d_n, T_2d = normalize_points_2d(pts_2d)
    pts_3d_n, T_3d = normalize_points_3d(pts_3d)

    N = len(pts_3d)
    A = np.zeros((2 * N, 12))
    for i in range(N):
        X, Y, Z = pts_3d_n[i]
        u, v = pts_2d_n[i]
        A[2 * i]     = [X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u]
        A[2 * i + 1] = [0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v]

    _, S, Vt = np.linalg.svd(A)
    # 取最小奇异值对应的右奇异向量（Vt 的最后一行）
    P_hat = Vt[-1, :].reshape(3, 4)

    # 逆归一化还原
    P = np.linalg.inv(T_2d) @ P_hat @ T_3d

    # 手性/正深度检查：确保物体位于相机前方 (P_3 * X_w > 0)
    test_pt_h = np.append(pts_3d[0], 1.0)
    if np.dot(P[2, :], test_pt_h) < 0:
        P = -P
    return P, S

# ==========================================
# 3. 从投影矩阵 P 解析分解内参 K 与外参 R, t
# ==========================================
def decompose_projection_matrix(P):
    """对应课件中的点积/叉积解析分解法（零倾斜假设）"""
    A = P[:, :3]
    b = P[:, 3]
    a1, a2, a3 = A[0], A[1], A[2]

    # 尺度因子 rho（正负号已由前面的手性检查保证为正）
    rho = 1.0 / np.linalg.norm(a3)

    # 点积提取主点 (u0, v0)
    u0 = (rho**2) * np.dot(a1, a3)
    v0 = (rho**2) * np.dot(a2, a3)

    # 叉积提取焦距 (fx, fy)
    a1_cross_a3 = np.cross(a1, a3)
    a2_cross_a3 = np.cross(a2, a3)
    fx = (rho**2) * np.linalg.norm(a1_cross_a3)
    fy = (rho**2) * np.linalg.norm(a2_cross_a3)

    # 构建正交旋转矩阵 R
    r3 = rho * a3
    r1 = a2_cross_a3 / np.linalg.norm(a2_cross_a3)
    r2 = np.cross(r3, r1)  # 保证右手系正交
    R = np.vstack([r1, r2, r3])

    # 恢复平移向量 t
    K = np.array([
        [fx, 0.0, u0],
        [0.0, fy, v0],
        [0.0, 0.0, 1.0]
    ])
    t = rho * (np.linalg.inv(K) @ b)
    return K, R, t

# ==========================================
# 4. 线性最小二乘初估径向畸变 k1, k2
# ==========================================
def estimate_distortion_linear(pts_3d, pts_2d, K, R, t):
    # 计算理想归一化平面坐标 (xn, yn)
    pts_cam = (R @ pts_3d.T).T + t
    xn = pts_cam[:, 0] / pts_cam[:, 2]
    yn = pts_cam[:, 1] / pts_cam[:, 2]
    r2 = xn**2 + yn**2

    # 反投影观测像素到畸变归一化平面 (xd, yd)
    xd = (pts_2d[:, 0] - K[0, 2]) / K[0, 0]
    yd = (pts_2d[:, 1] - K[1, 2]) / K[1, 1]

    N = len(pts_3d)
    M = np.zeros((2 * N, 2))
    d = np.zeros(2 * N)
    for i in range(N):
        M[2 * i]     = [xn[i] * r2[i], xn[i] * (r2[i]**2)]
        M[2 * i + 1] = [yn[i] * r2[i], yn[i] * (r2[i]**2)]
        d[2 * i]     = xd[i] - xn[i]
        d[2 * i + 1] = yd[i] - yn[i]

    k_est, _, _, _ = np.linalg.lstsq(M, d, rcond=None)
    return k_est[0], k_est[1]

# ==========================================
# 5. 列文伯格-马夸尔特 (LM) 非线性联合优化
# ==========================================
def refine_parameters_lm(pts_3d, pts_2d, theta_init, max_iter=50, tol=1e-10):
    theta = theta_init.copy()
    mu = 1e-3  # 初始阻尼因子
    eps = 1e-7  # 数值差分步长

    def compute_residuals(th):
        pred = project_points(pts_3d, th[0], th[1], th[2], th[3], th[4], th[5], th[6:9], th[9:12])
        return (pred - pts_2d).ravel()  # 2N 维残差向量

    r = compute_residuals(theta)
    cost = 0.5 * np.dot(r, r)

    for it in range(max_iter):
        # 数值差分计算 2N x 12 雅可比矩阵 J
        J = np.zeros((len(r), len(theta)))
        for j in range(len(theta)):
            theta_eps = theta.copy()
            theta_eps[j] += eps
            r_eps = compute_residuals(theta_eps)
            J[:, j] = (r_eps - r) / eps

        H = J.T @ J
        g = J.T @ r

        if np.linalg.norm(g, ord=np.inf) < tol:
            break

        # LM 阻尼更新试探
        step_accepted = False
        for _ in range(10):
            delta = np.linalg.solve(H + mu * np.eye(len(theta)), -g)
            if np.linalg.norm(delta) < tol * (np.linalg.norm(theta) + tol):
                step_accepted = True
                break

            theta_new = theta + delta
            r_new = compute_residuals(theta_new)
            cost_new = 0.5 * np.dot(r_new, r_new)

            if cost_new < cost:
                # 误差下降，接受更新并减小阻尼
                theta = theta_new
                r = r_new
                cost = cost_new
                mu = max(mu * 0.3, 1e-12)
                step_accepted = True
                break
            else:
                # 误差上升，拒绝更新并增大阻尼
                mu *= 5.0

        if not step_accepted or np.linalg.norm(delta) < tol:
            break

    return theta

# ==========================================
# 主验证流程：合成数据仿真测试
# ==========================================
def run_verification(noise_std=0.5):
    np.random.seed(42)

    # 1. 构造非共面的 3D 标定靶标（两个正交墙角平面，共 32 个点）
    grid = np.linspace(0.0, 0.3, 4)  # 0 ~ 30cm
    plane_xy = np.array([[x, y, 0.0] for x in grid for y in grid])      # Z=0 平面 (16点)
    plane_yz = np.array([[0.0, y, z] for y in grid for z in grid[1:]])  # X=0 平面 (12点)
    pts_3d = np.vstack([plane_xy, plane_yz])

    # 2. 设定相机真实参数 (Ground Truth)
    gt_fx, gt_fy, gt_u0, gt_v0 = 820.0, 825.0, 320.0, 240.0
    gt_k1, gt_k2 = -0.22, 0.06  # 典型广角镜头桶形畸变
    gt_rvec = np.array([0.35, -0.45, 0.15])
    gt_tvec = np.array([-0.15, -0.12, 0.85])

    # 生成理想像素坐标 + 高斯测量噪声
    pts_2d_clean = project_points(pts_3d, gt_fx, gt_fy, gt_u0, gt_v0, gt_k1, gt_k2, gt_rvec, gt_tvec)
    pts_2d_obs = pts_2d_clean + np.random.normal(0.0, noise_std, pts_2d_clean.shape)

    # 3. 阶段一：归一化 DLT + 解析分解（初值）
    P_dlt, singular_vals = solve_dlt(pts_3d, pts_2d_obs)
    K_init, R_init, t_init = decompose_projection_matrix(P_dlt)
    rvec_init = rodrigues_mat_to_vec(R_init)

    # 4. 阶段二：线性初估畸变
    k1_init, k2_init = estimate_distortion_linear(pts_3d, pts_2d_obs, K_init, R_init, t_init)
    theta_init = np.array([
        K_init[0, 0], K_init[1, 1], K_init[0, 2], K_init[1, 2],
        k1_init, k2_init,
        *rvec_init, *t_init
    ])

    # 5. 阶段三：LM 全局非线性精调
    theta_opt = refine_parameters_lm(pts_3d, pts_2d_obs, theta_init)

    # 计算各阶段重投影均方根误差 (RMSE)
    def calc_rmse(th):
        pred = project_points(pts_3d, th[0], th[1], th[2], th[3], th[4], th[5], th[6:9], th[9:12])
        return np.sqrt(np.mean(np.sum((pred - pts_2d_obs)**2, axis=1)))

    theta_no_dist = theta_init.copy()
    theta_no_dist[4:6] = 0.0

    print(f"=== 仿真验证结果 (像素噪声标准差 sigma = {noise_std} px) ===")
    print(f"DLT 最小两个奇异值: sigma_11 = {singular_vals[-2]:.4f}, sigma_12 = {singular_vals[-1]:.6f}")
    print(f"[重投影 RMSE] 纯线性 DLT(无畸变): {calc_rmse(theta_no_dist):.4f} px")
    print(f"[重投影 RMSE] 加入线性畸变初值  : {calc_rmse(theta_init):.4f} px")
    print(f"[重投影 RMSE] LM 全局联合精调后 : {calc_rmse(theta_opt):.4f} px\n")

    names = ["fx", "fy", "u0", "v0", "k1", "k2", "rx", "ry", "rz", "tx", "ty", "tz"]
    gt_all = [gt_fx, gt_fy, gt_u0, gt_v0, gt_k1, gt_k2, *gt_rvec, *gt_tvec]
    print(f"{'参数':<4} | {'真实值 (GT)':>10} | {'线性初值':>10} | {'LM精调结果':>10}")
    print("-" * 46)
    for name, g, ini, opt in zip(names, gt_all, theta_init, theta_opt):
        print(f"{name:<4} | {g:10.4f} | {ini:10.4f} | {opt:10.4f}")

if __name__ == "__main__":
    # 先测试无噪声极限精度，再测试带 0.5 像素噪声的真实工况
    run_verification(noise_std=0.0)
    print("\n" + "="*50 + "\n")
    run_verification(noise_std=0.5)
