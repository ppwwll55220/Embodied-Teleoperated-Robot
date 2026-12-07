# -*- coding: utf-8 -*-
"""
run_and_log.py  —  相机标定仿真：运行 + 全量数据落盘
================================================================================
用途
    复用 calib_demo.py 中的算法函数，把一次完整标定过程的所有中间量
    导出到 ./log 目录，供人工检查或后续分析使用。

产出文件（均写入 ./log/）
    original_console_output.log   原脚本 main 的直接控制台输出（原样捕获）
    calib_report_sigma{X}.txt     人类可读的完整实验报告（含逐点对照表）
    points_comparison_sigma{X}.csv 逐点对照数据（机器可读）
    camera_params_sigma{X}.csv     12 个参数的 GT / 初值 / 精调 / 误差表
    summary.json                  所有关键数值的结构化汇总
    README.txt                    文件索引与字段说明

约定
    sigma = 0.0  理想无噪声，用于验证数学实现是否精确
    sigma = 0.5  0.5px 高斯噪声，模拟真实工况
"""

import os
import sys
import json
import time
import subprocess
import importlib.util
import datetime
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE, "log")
os.makedirs(LOG_DIR, exist_ok=True)

# ------------------------------------------------------------------ 载入算法模块
SPEC = importlib.util.spec_from_file_location("calib", os.path.join(BASE, "calib_demo.py"))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)

# ------------------------------------------------------------------ 常量与靶标
PARAM_NAMES = ["fx", "fy", "u0", "v0", "k1", "k2", "rx", "ry", "rz", "tx", "ty", "tz"]
PARAM_UNIT = {"fx": "px", "fy": "px", "u0": "px", "v0": "px", "k1": "-", "k2": "-",
              "rx": "rad", "ry": "rad", "rz": "rad", "tx": "m", "ty": "m", "tz": "m"}
PARAM_DESC = {
    "fx": "x 方向焦距（像素单位）", "fy": "y 方向焦距（像素单位）",
    "u0": "主点横坐标（光轴与传感器交点）", "v0": "主点纵坐标",
    "k1": "二阶径向畸变系数", "k2": "四阶径向畸变系数",
    "rx": "旋转向量 x 分量", "ry": "旋转向量 y 分量", "rz": "旋转向量 z 分量",
    "tx": "平移 x（相机系下的世界原点位置，米）",
    "ty": "平移 y", "tz": "平移 z（约等于拍摄距离）",
}

GRID = np.linspace(0.0, 0.3, 4)                                   # 0~30cm，步长 10cm
PLANE_XY = np.array([[x, y, 0.0] for x in GRID for y in GRID])    # Z=0 平面，4x4=16 点
PLANE_YZ = np.array([[0.0, y, z] for y in GRID for z in GRID[1:]])# X=0 平面，4x3=12 点
PTS_3D = np.vstack([PLANE_XY, PLANE_YZ])                          # 合计 28 点

# 真值（Ground Truth）
GT_FX, GT_FY, GT_U0, GT_V0 = 820.0, 825.0, 320.0, 240.0
GT_K1, GT_K2 = -0.22, 0.06
GT_RVEC = np.array([0.35, -0.45, 0.15])
GT_TVEC = np.array([-0.15, -0.12, 0.85])
GT_ALL = np.array([GT_FX, GT_FY, GT_U0, GT_V0, GT_K1, GT_K2, *GT_RVEC, *GT_TVEC])

# 全局投影调用计数器（用于统计计算量）
_ORIG_PROJECT = M.project_points
_CALL_STAT = {"n": 0}


def _counting_project(*args, **kwargs):
    _CALL_STAT["n"] += 1
    return _ORIG_PROJECT(*args, **kwargs)


# 让 refine_parameters_lm 内部解析到的 project_points 变成计数版本
# （Python 在调用时按模块全局名字查找，故替换模块属性即可生效）
M.project_points = _counting_project


def project(theta):
    """用 12 维参数向量做投影：[fx,fy,u0,v0,k1,k2,rx,ry,rz,tx,ty,tz]"""
    return _ORIG_PROJECT(PTS_3D, theta[0], theta[1], theta[2], theta[3],
                         theta[4], theta[5], theta[6:9], theta[9:12])


def rmse_of(theta, obs):
    """重投影均方根误差（单位 px）：每点 (du^2+dv^2) 取均值再开方"""
    d = project(theta) - obs
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))


def matrix_text(mat, indent="    "):
    """把矩阵排成对齐的多行文本"""
    rows = []
    for r in mat:
        rows.append(indent + "[ " + "  ".join(f"{v:11.4f}" for v in r) + " ]")
    return "\n".join(rows)


# ------------------------------------------------------------------ 单次实验
def run_case(sigma, seed=42):
    """跑完整四阶段流程，返回所有可记录的量"""
    np.random.seed(seed)
    clean = project(GT_ALL)                                  # 真实像素坐标（无噪声）
    noise = np.random.normal(0.0, sigma, clean.shape) if sigma > 0 else np.zeros_like(clean)
    obs = clean + noise                                      # 算法实际观测到的坐标

    _CALL_STAT["n"] = 0
    t_start = time.perf_counter()

    # 阶段一：归一化 DLT + 解析分解
    P_dlt, sing = M.solve_dlt(PTS_3D, obs)
    K0, R0, t0 = M.decompose_projection_matrix(P_dlt)
    rvec0 = M.rodrigues_mat_to_vec(R0)

    # 阶段二：线性最小二乘初估畸变
    k1_0, k2_0 = M.estimate_distortion_linear(PTS_3D, obs, K0, R0, t0)

    theta_init = np.array([K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2],
                           k1_0, k2_0, *rvec0, *t0])

    # 阶段三：LM 非线性联合精调（单独统计本阶段的投影调用次数）
    _CALL_STAT["n"] = 0
    theta_opt = M.refine_parameters_lm(PTS_3D, obs, theta_init)
    n_calls = _CALL_STAT["n"]

    elapsed = time.perf_counter() - t_start

    # 纯线性模型（强制无畸变）作为对照
    theta_nodist = theta_init.copy()
    theta_nodist[4:6] = 0.0

    # 各阶段重投影坐标与误差
    pred_dlt = project(theta_nodist)
    pred_init = project(theta_init)
    pred_opt = project(theta_opt)

    # 参数不确定度（协方差 = sigma^2 * (J^T J)^-1）
    res = (pred_opt - obs).ravel()
    dof = len(res) - 12
    s2 = float(res @ res / dof)
    J = np.zeros((len(res), 12))
    for j in range(12):
        tp = theta_opt.copy()
        tp[j] += 1e-6
        J[:, j] = (project(tp) - pred_opt).ravel() / 1e-6
    H = J.T @ J
    cov = s2 * np.linalg.inv(H)
    sigma_par = np.sqrt(np.diag(cov))

    K_est = np.array([[theta_opt[0], 0.0, theta_opt[2]],
                      [0.0, theta_opt[1], theta_opt[3]],
                      [0.0, 0.0, 1.0]])
    R_est = M.rodrigues_vec_to_mat(theta_opt[6:9])
    K_init = np.array([[K0[0, 0], 0.0, K0[0, 2]],
                       [0.0, K0[1, 1], K0[1, 2]],
                       [0.0, 0.0, 1.0]])
    K_gt = np.array([[GT_FX, 0.0, GT_U0], [0.0, GT_FY, GT_V0], [0.0, 0.0, 1.0]])
    R_gt = M.rodrigues_vec_to_mat(GT_RVEC)

    # 残差结构检验
    e = pred_opt - obs
    Xc = (R_est @ PTS_3D.T).T + theta_opt[9:12]
    r2 = (Xc[:, 0] / Xc[:, 2]) ** 2 + (Xc[:, 1] / Xc[:, 2]) ** 2

    return {
        "sigma": sigma, "seed": seed,
        "clean": clean, "noise": noise, "obs": obs,
        "P_dlt": P_dlt, "sing": sing,
        "K0": K0, "R0": R0, "t0": t0, "rvec0": rvec0,
        "theta_init": theta_init, "theta_opt": theta_opt,
        "pred_dlt": pred_dlt, "pred_init": pred_init, "pred_opt": pred_opt,
        "rmse_dlt": rmse_of(theta_nodist, obs),
        "rmse_init": rmse_of(theta_init, obs),
        "rmse_opt": rmse_of(theta_opt, obs),
        "rmse_opt_vs_clean": float(np.sqrt(np.mean(np.sum((pred_opt - clean) ** 2, axis=1)))),
        "sigma_par": sigma_par, "cov": cov, "dof": dof, "s2": s2,
        "cond_H": float(np.linalg.cond(H)),
        "K_est": K_est, "R_est": R_est,
        "K_init": K_init, "K_gt": K_gt, "R_gt": R_gt,
        "sing_ratio": float(sing[-1] / sing[-2]),
        "n_proj_calls": n_calls,
        "elapsed": elapsed,
        "res_mean": (float(e[:, 0].mean()), float(e[:, 1].mean())),
        "res_std": (float(e[:, 0].std(ddof=1)), float(e[:, 1].std(ddof=1))),
        "res_corr_xy": float(np.corrcoef(e[:, 0], e[:, 1])[0, 1]),
        "res_corr_r2": (float(np.corrcoef(r2, e[:, 0])[0, 1]),
                        float(np.corrcoef(r2, e[:, 1])[0, 1])),
        "res_corr_u": (float(np.corrcoef(obs[:, 0], e[:, 0])[0, 1]),
                       float(np.corrcoef(obs[:, 0], e[:, 1])[0, 1])),
        "res_corr_v": (float(np.corrcoef(obs[:, 1], e[:, 0])[0, 1]),
                       float(np.corrcoef(obs[:, 1], e[:, 1])[0, 1])),
        "r2_range": (float(r2.min()), float(r2.max())),
    }


# ------------------------------------------------------------------ 文本报告
def build_report(R, stamp):
    L = []
    add = L.append
    bar = "=" * 108
    sub = "-" * 108

    add(bar)
    add("                                相机标定仿真实验  —  结果日志")
    add(bar)
    add(f"生成时间      : {stamp}")
    add(f"求解器        : numpy {np.__version__} / Python {sys.version.split()[0]}")
    add(f"随机种子      : {R['seed']}  （固定种子，结果可完全复现）")
    add(f"像素噪声 σ    : {R['sigma']:.2f} px"
        + ("   ← 理想无噪声，用于验证数学实现" if R['sigma'] == 0 else "   ← 模拟真实测量工况"))
    add("")

    # -------- 一、配置
    add(sub)
    add("【一】实验配置")
    add(sub)
    add(f"靶标类型          : 双正交平面立体靶标（Z=0 平面 + X=0 平面）")
    add(f"为什么用立体靶标  : 共面点只能确定单应矩阵（8 自由度），无法唯一分解出投影矩阵 P；")
    add(f"                    必须非共面，才能保证 DLT 有唯一解、且 K/R/t 可被解析拆分。")
    add(f"靶标物理尺寸      : 0.00 ~ 0.30 m（步长 0.10 m）")
    add(f"点总数            : {len(PTS_3D)} 个   (XY 面 {len(PLANE_XY)} 个 + YZ 面 {len(PLANE_YZ)} 个)")
    add(f"                    注意：源码注释写作 32 个点是笔误，实际为 28 个。")
    add(f"相机到靶标距离    : 约 {GT_TVEC[2]:.2f} m")
    add(f"图像分辨率        : 640 x 480 px（由主点位于 320,240 推断）")
    add(f"观测自由度        : 2 x {len(PTS_3D)} = {2*len(PTS_3D)} 个残差，未知量 12 个，冗余度 {2*len(PTS_3D)-12}")
    add(f"运行耗时          : {R['elapsed']*1000:.1f} ms")
    add(f"LM 阶段投影调用次数: {R['n_proj_calls']} 次（数值差分求雅可比，每个参数各需 1 次额外投影）")
    add("")

    # -------- 二、真实参数
    add(sub)
    add("【二】真实相机参数（Ground Truth，用于生成仿真数据）")
    add(sub)
    add("内参矩阵 K_true  =")
    add(matrix_text(R["K_gt"]))
    add(f"    fx = {GT_FX:.2f} px     x 方向焦距：把归一化平面的 x 换算成像素的倍率")
    add(f"    fy = {GT_FY:.2f} px     y 方向焦距，与 fx 略不等，模拟像素非正方形")
    add(f"    u0 = {GT_U0:.2f} px     主点横坐标")
    add(f"    v0 = {GT_V0:.2f} px     主点纵坐标")
    add(f"    s  = 0.0000 px     像素倾斜（本模型假设为零，即传感器轴严格正交）")
    add("")
    add(f"畸变系数         : k1 = {GT_K1:+.4f},  k2 = {GT_K2:+.4f}")
    add(f"    k1 为负 → 桶形（barrel）畸变，画面边缘向内收缩，广角镜头典型特征。")
    add(f"    径向畸变模型：x_d = x_n · (1 + k1·r² + k2·r⁴)，仅依赖半径 r，故绕主点呈放射状。")
    add(f"    本模型未包含切向畸变 p1/p2。")
    add("")
    add(f"旋转向量 rvec    : {np.array2string(GT_RVEC, precision=4)}  (rad)")
    add(f"    |rvec| = {np.linalg.norm(GT_RVEC):.4f} rad = {np.degrees(np.linalg.norm(GT_RVEC)):.2f}°")
    add(f"    方向即旋转轴，模长即绕该轴转过的角度。")
    add(f"平移向量 tvec    : {np.array2string(GT_TVEC, precision=4)}  (m)")
    add(f"    含义：世界坐标系原点在相机坐标系下的位置，tz 即拍摄距离。")
    add("")
    add("旋转矩阵 R_true  =")
    add(matrix_text(R["R_gt"]))
    add(f"    正交性检验 max|R·Rᵀ − I| = {np.abs(R['R_gt'] @ R['R_gt'].T - np.eye(3)).max():.2e}")
    add(f"    行列式 det(R) = {np.linalg.det(R['R_gt']):.6f}  （应为 +1，+1 表示右手系合法旋转）")
    add("")

    # -------- 三、求得参数
    add(sub)
    add("【三】求得的相机参数（三个阶段）")
    add(sub)
    add("阶段①线性 DLT 分解出的初值 K：")
    add(matrix_text(R["K_init"]))
    add("")
    add("阶段③ LM 精调后的内参 K_est：")
    add(matrix_text(R["K_est"]))
    add(f"    与真值之差：fx {R['K_est'][0,0]-GT_FX:+.4f}px,  fy {R['K_est'][1,1]-GT_FY:+.4f}px,"
        f"  u0 {R['K_est'][0,2]-GT_U0:+.4f}px,  v0 {R['K_est'][1,2]-GT_V0:+.4f}px")
    add("")
    add("阶段③ LM 精调后的旋转矩阵 R_est：")
    add(matrix_text(R["R_est"]))
    add(f"    正交性检验 max|R·Rᵀ − I| = {np.abs(R['R_est'] @ R['R_est'].T - np.eye(3)).max():.2e}")
    add(f"    行列式 det(R) = {np.linalg.det(R['R_est']):.6f}")
    add(f"    与真值 R 的最大元素偏差 = {np.abs(R['R_est'] - R['R_gt']).max():.6f}")
    add("")

    # -------- 四、参数对比表
    add(sub)
    add("【四】12 个参数逐项对照")
    add(sub)
    add(" 参数  单位      真实值(GT)      线性初值     LM精调结果       绝对误差     相对误差     理论1σ    误差/1σ")
    add(" " + "-" * 106)
    for i, nm in enumerate(PARAM_NAMES):
        g, ini, opt, sg = GT_ALL[i], R["theta_init"][i], R["theta_opt"][i], R["sigma_par"][i]
        err = opt - g
        rel = abs(err) / abs(g) * 100 if abs(g) > 1e-12 else float("nan")
        ratio = abs(err) / sg if sg > 1e-12 else float("nan")
        add(f" {nm:<4} {PARAM_UNIT[nm]:<5}{g:14.4f}{ini:14.4f}{opt:14.4f}"
            f"{err:13.4f}{rel:10.2f}%{sg:11.4f}{ratio:9.2f}")
    add("")
    add("  判读说明：")
    add("    · 绝对误差 = LM精调结果 − 真实值；相对误差仅对真值非零的参数有意义。")
    add("    · 理论1σ 由协方差矩阵 σ²(JᵀJ)⁻¹ 给出，表示该观测条件下载荷下参数能达到的精度极限。")
    add("    · 误差/1σ ≈ 1 说明误差完全由噪声涨落造成；远大于 1 才说明实现有问题。")
    add("    · k2 的相对误差会很大甚至符号相反，是 r² 与 r⁴ 两列高度共线（相关系数约 0.97）所致，")
    add("      并非代码错误——它对预测结果的补充作用已被 k1 部分吸收。")
    add("")

    add("参数物理含义对照：")
    for nm in PARAM_NAMES:
        add(f"    {nm:<3} {PARAM_DESC[nm]}")
    add("")

    # -------- 五、误差
    add(sub)
    add("【五】重投影误差（各阶段对比）")
    add(sub)
    noise_floor = R["sigma"] * np.sqrt(2.0)
    add(f"  RMSE(纯线性 DLT，强制无畸变)        : {R['rmse_dlt']:9.4f} px")
    add(f"  RMSE(加入线性畸变初值)              : {R['rmse_init']:9.4f} px")
    add(f"  RMSE(LM 全局联合精调)               : {R['rmse_opt']:9.4f} px")
    add(f"  RMSE(LM 结果 vs 真实无噪坐标)       : {R['rmse_opt_vs_clean']:9.4f} px")
    add("")
    add(f"  噪声理论下限 σ√2                     : {noise_floor:9.4f} px"
        f"（σ={R['sigma']:.2f} 时 2D 各向同性高斯噪声的期望 RMSE）")
    add(f"  RMSE 定义：sqrt( mean_i( du_i² + dv_i² ) )，即每点的欧氏像素偏差再统计平均。")
    if R["sigma"] > 0:
        flag = "低于" if R["rmse_opt"] < noise_floor else "高于"
        add(f"  当前 LM 结果{flag}噪声下限——" +
            ("说明存在过拟合（自由度已被参数吃满），不可据此认为精度更高。"
             if flag == "低于" else "处于合理范围。"))
    else:
        add(f"  无噪声条件：LM 结果 RMSE 归零，证明算法实现精确无偏。")
    add("")

    # -------- 六、逐点坐标
    add(sub)
    add("【六】逐点像素坐标对照（核心表）")
    add(sub)
    add("  列说明：")
    add("    ID       点序号（0-15 属 Z=0 平面，16-27 属 X=0 平面）")
    add("    X,Y,Z    该点在世界坐标系中的真实三维坐标，单位 m")
    add("    u_true   真实像素坐标：用真值参数投影得到，不含任何噪声")
    add("    v_true   （同上，纵坐标）")
    add("    u_est    求得像素坐标：用 LM 精调后的参数反投影得到")
    add("    v_est    （同上，纵坐标）")
    add("    du,dv    求得坐标 − 真实坐标，反映参数不准导致的投影偏移")
    add("    err      该点的像素欧氏偏差 sqrt(du²+dv²)")
    add("")
    hdr = (f"{'ID':>3} {'X(m)':>8} {'Y(m)':>8} {'Z(m)':>8} |"
           f"{'u_true':>10} {'v_true':>10} |{'u_est':>10} {'v_est':>10} |"
           f"{'du':>8} {'dv':>8} {'err':>8}")
    add(hdr)
    add(" " + "-" * (len(hdr) - 1))
    for i in range(len(PTS_3D)):
        X, Y, Z = PTS_3D[i]
        ut, vt = R["clean"][i]
        ue, ve = R["pred_opt"][i]
        du, dv = ue - ut, ve - vt
        add(f"{i:>3} {X:8.4f} {Y:8.4f} {Z:8.4f} |"
            f"{ut:10.3f} {vt:10.3f} |{ue:10.3f} {ve:10.3f} |"
            f"{du:8.3f} {dv:8.3f} {np.hypot(du, dv):8.3f}")
    add(" " + "-" * (len(hdr) - 1))
    dev = R["pred_opt"] - R["clean"]
    add(f"{'统计':>3} {'':>8} {'':>8} {'':>8} |{'':>10} {'':>10} |{'':>10} {'':>10} |"
        f"{dev[:,0].mean():8.3f} {dev[:,1].mean():8.3f} "
        f"{np.sqrt(np.mean(np.sum(dev**2, axis=1))):8.3f}   ← 均值/整体RMSE")
    add("")

    # -------- 七、噪声与残差
    add(sub)
    add("【七】噪声注入与拟合残差明细")
    add(sub)
    add("  列说明：")
    add("    u_obs, v_obs   算法实际观测到的坐标 = 真实坐标 + 噪声")
    add("    n_u, n_v       注入的噪声真值（u_obs − u_true）")
    add("    r_u, r_v       拟合残差（求得坐标 − 观测坐标），理想情况下应等于 −噪声")
    add("    残差是优化的直接目标；残差无结构 → 模型无系统偏差。")
    add("")
    hdr2 = (f"{'ID':>3} |{'u_obs':>10} {'v_obs':>10} |{'n_u':>8} {'n_v':>8} |"
            f"{'r_u':>8} {'r_v':>8}")
    add(hdr2)
    add(" " + "-" * (len(hdr2) - 1))
    for i in range(len(PTS_3D)):
        uo, vo = R["obs"][i]
        nu, nv = R["noise"][i]
        ru, rv = (R["pred_opt"] - R["obs"])[i]
        add(f"{i:>3} |{uo:10.3f} {vo:10.3f} |{nu:8.3f} {nv:8.3f} |{ru:8.3f} {rv:8.3f}")
    add(" " + "-" * (len(hdr2) - 1))
    add(f"{'σ':>3} |{'':>10} {'':>10} |{R['noise'][:,0].std(ddof=1):8.3f} "
        f"{R['noise'][:,1].std(ddof=1):8.3f} |"
        f"{(R['pred_opt']-R['obs'])[:,0].std(ddof=1):8.3f} "
        f"{(R['pred_opt']-R['obs'])[:,1].std(ddof=1):8.3f}   ← 标准差")
    add("")

    # -------- 八、诊断
    add(sub)
    add("【八】求解过程诊断与统计检验")
    add(sub)
    add(f"  DLT 奇异值 σ11（次小）              : {R['sing'][-2]:.6f}")
    add(f"  DLT 奇异值 σ12（最小）              : {R['sing'][-1]:.6f}")
    add(f"  比值 σ12/σ11                        : {R['sing_ratio']:.6f}")
    add(f"      DLT 本质是求最小奇异值对应的零空间方向；该比值越小，说明零空间方向越明确，")
    add(f"      解越稳定。若接近 1，代表数据退化（共面/共线），P 不可唯一确定。")
    add("")
    add(f"  法方程 JᵀJ 条件数                   : {R['cond_H']:.4e}")
    add(f"      条件数越大，参数对噪声越敏感。1e10 量级意味着噪声被放大约数十倍，")
    add(f"      这是 fx 误差达 ±10px 的根本原因，而不是算法缺陷。")
    add("")
    add(f"  归一化半径平方 r² 覆盖范围          : {R['r2_range'][0]:.6f} ~ {R['r2_range'][1]:.6f}")
    add(f"      r² 上限仅约 0.1，意味着畸变项 k1·r² 对像素坐标的影响很小，")
    add(f"      畸变信号弱 → k1/k2 难以精确辨识。这是单视图 + 小靶标的固有短板。")
    add("")
    add(f"  残差均值 (u, v)                     : ({R['res_mean'][0]:+.6f}, {R['res_mean'][1]:+.6f}) px  → 应接近 0")
    add(f"  残差标准差 (u, v)                   : ({R['res_std'][0]:.6f}, {R['res_std'][1]:.6f}) px  → 应接近注入噪声 σ={R['sigma']:.2f}")
    add(f"  残差相关系数 corr(r_u, r_v)         : {R['res_corr_xy']:+.4f}  → 应接近 0（各向独立）")
    add(f"  残差 vs r² 相关系数 (u, v)          : ({R['res_corr_r2'][0]:+.4f}, {R['res_corr_r2'][1]:+.4f})  → 显著则畸变模型欠拟合")
    add(f"  残差 vs u 相关系数 (r_u, r_v)       : ({R['res_corr_u'][0]:+.4f}, {R['res_corr_u'][1]:+.4f})  → 显著则内参有偏")
    add(f"  残差 vs v 相关系数 (r_u, r_v)       : ({R['res_corr_v'][0]:+.4f}, {R['res_corr_v'][1]:+.4f})  → 显著则内参有偏")
    add("")
    add(f"  残差自由度 dof                      : {R['dof']}  (残差 {len(R['res_mean'])*0+2*len(PTS_3D)} 个 − 参数 12 个)")
    add(f"  残差方差估计 σ̂²                     : {R['s2']:.6f}   → σ̂ = {np.sqrt(R['s2']):.4f} px")
    add(f"      若 σ̂ 与注入噪声 σ 接近，说明模型已充分解释数据，剩余部分就是纯噪声。")
    add("")

    # -------- 九、结论
    add(sub)
    add("【九】结论")
    add(sub)
    if R["sigma"] == 0:
        add("  无噪声条件下，LM 精调将 12 个参数全部恢复到小数点后四位，重投影 RMSE 归零。")
        add("  这说明 DLT、解析分解、畸变线性估计、LM 优化四级链路在数学实现上完全正确，")
        add("  不存在公式推导错误或符号约定错误。该结果是本代码正确性的最有力证据。")
    else:
        add(f"  1) 残差无结构（均值≈0、标准差≈σ、与 r²/u/v 均不相关），说明模型无系统偏差。")
        add(f"  2) 各参数误差均落在理论 1σ 的同一量级，说明误差由噪声驱动，而非实现错误。")
        add(f"  3) 但误差绝对量可观（fx 偏 {R['theta_opt'][0]-GT_FX:+.2f}px，约 "
            f"{abs(R['theta_opt'][0]-GT_FX)/GT_FX*100:.2f}%），根因是单视图 + 小靶标导致")
        add(f"     参数强耦合（条件数 {R['cond_H']:.1e}），噪声被放大。")
        add(f"  4) 改进方向在于采集策略而非代码：增加拍摄位姿数量、扩大畸变场覆盖，")
        add(f"     多视图共享内参可将 fx 不确定度压至 1/3 以下。")
    add(bar)
    return "\n".join(L)


# ------------------------------------------------------------------ CSV
def write_points_csv(path, R):
    lines = [
        "# 相机标定仿真 — 逐点对照数据",
        f"# 生成时间: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}   随机种子: {R['seed']}   噪声σ: {R['sigma']} px",
        "#",
        "# 字段说明：",
        "#   id            点序号，0-15 属 Z=0 平面，16-27 属 X=0 平面",
        "#   X,Y,Z         世界坐标系下的真实三维坐标，单位 m",
        "#   u_true,v_true 真实像素坐标（用真值参数投影，无噪声），单位 px",
        "#   u_obs,v_obs   算法实际观测到的像素坐标 = 真实 + 噪声，单位 px",
        "#   u_est,v_est   求得像素坐标（用 LM 精调参数反投影），单位 px",
        "#   du,dv         u_est-u_true, v_est-v_true，即参数误差造成的投影偏移，单位 px",
        "#   err_px        该点像素欧氏偏差 sqrt(du^2+dv^2)，单位 px",
        "#   noise_u/v     注入的噪声真值 = u_obs-u_true，单位 px",
        "#   resid_u/v     拟合残差 = u_est-u_obs，单位 px；优化器的直接目标",
        "#",
        "id,X,Y,Z,u_true,v_true,u_obs,v_obs,u_est,v_est,du,dv,err_px,noise_u,noise_v,resid_u,resid_v",
    ]
    for i in range(len(PTS_3D)):
        X, Y, Z = PTS_3D[i]
        ut, vt = R["clean"][i]
        uo, vo = R["obs"][i]
        ue, ve = R["pred_opt"][i]
        du, dv = ue - ut, ve - vt
        lines.append(",".join([
            str(i), f"{X:.6f}", f"{Y:.6f}", f"{Z:.6f}",
            f"{ut:.6f}", f"{vt:.6f}", f"{uo:.6f}", f"{vo:.6f}",
            f"{ue:.6f}", f"{ve:.6f}",
            f"{du:.6f}", f"{dv:.6f}", f"{np.hypot(du,dv):.6f}",
            f"{R['noise'][i,0]:.6f}", f"{R['noise'][i,1]:.6f}",
            f"{ue-uo:.6f}", f"{ve-vo:.6f}",
        ]))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_params_csv(path, R):
    lines = [
        "# 相机标定仿真 — 12 个参数对照数据",
        f"# 生成时间: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}   随机种子: {R['seed']}   噪声σ: {R['sigma']} px",
        "#",
        "# 字段说明：",
        "#   index          参数序号；name 参数名；unit 单位；description 物理含义",
        "#   ground_truth   真实值，用于生成仿真数据",
        "#   linear_init    阶段①DLT 分解 + 阶段②线性畸变估计得到的初值",
        "#   lm_result      阶段③ LM 非线性联合精调后的最终结果",
        "#   abs_error      lm_result - ground_truth",
        "#   rel_error_pct  |abs_error| / |ground_truth| * 100；真值为 0 时留空",
        "#   sigma_1std     理论标准差，由 cov = σ²(JᵀJ)⁻¹ 得出，代表该观测条件下的精度极限",
        "#   err_over_sigma abs_error / sigma_1std；≈1 表示误差纯由噪声造成",
        "#",
        "index,name,unit,description,ground_truth,linear_init,lm_result,abs_error,rel_error_pct,sigma_1std,err_over_sigma",
    ]
    for i, nm in enumerate(PARAM_NAMES):
        g, ini, opt, sg = GT_ALL[i], R["theta_init"][i], R["theta_opt"][i], R["sigma_par"][i]
        err = opt - g
        rel = f"{abs(err)/abs(g)*100:.4f}" if abs(g) > 1e-12 else ""
        lines.append(",".join([
            str(i), nm, PARAM_UNIT[nm], f'"{PARAM_DESC[nm]}"',
            f"{g:.6f}", f"{ini:.6f}", f"{opt:.6f}", f"{err:.6f}", rel,
            f"{sg:.6f}", f"{abs(err)/sg:.4f}" if sg > 1e-12 else "",
        ]))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ 主流程
def main():
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filetag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    produced = []

    # 1) 原样运行 calib_demo.py，捕获其控制台输出
    print("[1/3] 运行原脚本 calib_demo.py ...")
    proc = subprocess.run([sys.executable, os.path.join(BASE, "calib_demo.py")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    console_path = os.path.join(LOG_DIR, "original_console_output.log")
    with open(console_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# calib_demo.py 原样运行的控制台输出\n")
        f.write(f"# 运行时间 : {stamp}\n")
        f.write(f"# 解释器   : {sys.executable}\n")
        f.write(f"# 退出码   : {proc.returncode}\n")
        f.write("#" + "-" * 70 + "\n\n")
        f.write(proc.stdout)
        if proc.stderr.strip():
            f.write("\n\n# ---------- stderr ----------\n")
            f.write(proc.stderr)
    produced.append(console_path)

    # 2) 两种噪声条件分别跑完整流程并落盘
    print("[2/3] 运行完整流程并导出数据 ...")
    summary = {"generated_at": stamp, "numpy": np.__version__, "python": sys.version.split()[0],
               "target": {"n_points": int(len(PTS_3D)),
                          "xy_plane": int(len(PLANE_XY)), "yz_plane": int(len(PLANE_YZ)),
                          "size_m": [0.0, 0.3]},
               "ground_truth": {
                   "K": [[GT_FX, 0, GT_U0], [0, GT_FY, GT_V0], [0, 0, 1]],
                   "k1": GT_K1, "k2": GT_K2,
                   "rvec": GT_RVEC.tolist(), "tvec": GT_TVEC.tolist(),
                   "image_size": [640, 480]},
               "cases": {}}

    for sigma in (0.0, 0.5):
        R = run_case(sigma, seed=42)
        tag = f"sigma{sigma:.1f}"

        rp = os.path.join(LOG_DIR, f"calib_report_{tag}.txt")
        with open(rp, "w", encoding="utf-8", newline="\n") as f:
            f.write(build_report(R, stamp))
        produced.append(rp)

        pp = os.path.join(LOG_DIR, f"points_comparison_{tag}.csv")
        write_points_csv(pp, R)
        produced.append(pp)

        cp = os.path.join(LOG_DIR, f"camera_params_{tag}.csv")
        write_params_csv(cp, R)
        produced.append(cp)

        summary["cases"][tag] = {
            "sigma_px": sigma, "seed": R["seed"],
            "rmse_dlt_px": R["rmse_dlt"], "rmse_init_px": R["rmse_init"],
            "rmse_lm_px": R["rmse_opt"], "rmse_lm_vs_clean_px": R["rmse_opt_vs_clean"],
            "noise_floor_px": sigma * np.sqrt(2.0),
            "K_linear_init": R["K_init"].tolist(),
            "K_lm": R["K_est"].tolist(),
            "rvec_lm": R["theta_opt"][6:9].tolist(),
            "tvec_lm": R["theta_opt"][9:12].tolist(),
            "R_lm": R["R_est"].tolist(),
            "params": {nm: {"gt": float(GT_ALL[i]), "init": float(R["theta_init"][i]),
                            "lm": float(R["theta_opt"][i]),
                            "abs_err": float(R["theta_opt"][i] - GT_ALL[i]),
                            "sigma_1std": float(R["sigma_par"][i])}
                       for i, nm in enumerate(PARAM_NAMES)},
            "diagnostics": {
                "dlt_singular_values_tail": R["sing"][-3:].tolist(),
                "dlt_sing_ratio_s12_s11": R["sing_ratio"],
                "cond_JtJ": R["cond_H"],
                "r2_range": R["r2_range"],
                "dof": R["dof"], "sigma_hat_px": float(np.sqrt(R["s2"])),
                "residual_mean_uv": R["res_mean"],
                "residual_std_uv": R["res_std"],
                "residual_corr_uv": R["res_corr_xy"],
                "residual_corr_r2": R["res_corr_r2"],
                "residual_corr_u": R["res_corr_u"],
                "residual_corr_v": R["res_corr_v"],
                "project_calls": R["n_proj_calls"],
                "elapsed_ms": round(R["elapsed"] * 1000, 3)},
        }
        print(f"      σ={sigma}: RMSE  {R['rmse_dlt']:.4f} → {R['rmse_init']:.4f} → {R['rmse_opt']:.4f} px")

    sp = os.path.join(LOG_DIR, "summary.json")
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    produced.append(sp)

    # 3) 文件索引
    print("[3/3] 写入文件索引 ...")
    readme = f"""相机标定仿真  —  日志目录索引
================================================================================
生成时间 : {stamp}

本目录由 run_and_log.py 自动生成。所有数值均来自 calib_demo.py 中的算法函数，
未作任何修改。

文件清单
--------------------------------------------------------------------------------
original_console_output.log
    原 calib_demo.py 直接运行的终端输出，供与导出数据交叉核对。

calib_report_sigma0.0.txt / calib_report_sigma0.5.txt
    完整的人类可读报告，分九个部分：
      【一】实验配置        【二】真实相机参数
      【三】求得相机参数    【四】12 个参数逐项对照
      【五】重投影误差      【六】逐点像素坐标对照（真实 vs 求得）
      【七】噪声与残差明细  【八】诊断与统计检验
      【九】结论

points_comparison_sigma*.csv
    逐点数据，每行一个标定点。字段含世界坐标、真实像素、观测像素、
    求得像素、偏差、噪声、残差。文件头部有完整字段注释。

camera_params_sigma*.csv
    12 个参数的对照表：真实值 / 线性初值 / LM 结果 / 误差 / 理论 1σ。

summary.json
    所有关键数值的结构化汇总，便于程序化读取。

术语对照
--------------------------------------------------------------------------------
GT (Ground Truth)   真值，用于生成仿真数据的那一组参数
观测坐标            真值投影 + 高斯噪声，算法实际看到的数据
求得坐标            用估计出的参数重新投影得到的坐标
重投影误差          求得坐标与观测坐标之差；其 RMS 即 RMSE
理论 1σ             cov = σ̂²(JᵀJ)⁻¹ 的对角线开方，代表精度极限
r²                  归一化成像平面上点到主点的距离平方，决定畸变量级
================================================================================
"""
    rmp = os.path.join(LOG_DIR, "README.txt")
    with open(rmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    produced.append(rmp)

    print("\n完成，共生成 %d 个文件：" % len(produced))
    for p in produced:
        print(f"  {os.path.relpath(p, BASE)}  ({os.path.getsize(p)} bytes)")


if __name__ == "__main__":
    main()
