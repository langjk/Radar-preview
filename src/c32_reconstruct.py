"""镭神 C32 — 离线点云去噪与高质量曲面重建
读取 data/captures/c32_capture.npz，执行多阶段去噪 + 网格拓扑面重建。
依赖: pip install numpy open3d
用法: python src/c32_reconstruct.py [capture.npz] [--poisson] [--export mesh.ply] [--no-smooth]
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import open3d as o3d

# ── 雷达参数 (与 c32_avg_mesh.py 一致) ──
CHANNELS_PER_BLOCK = 32
DISTANCE_RESOLUTION = 0.0025

VERT_ANGLES_DEG = np.array([
    -16, -8, 0, 8, -15, -7, 1, 9,
    -14, -6, 2, 10, -13, -5, 3, 11,
    -12, -4, 4, 12, -11, -3, 5, 13,
    -10, -2, 6, 14, -9, -1, 7, 15
], dtype=np.float64)
VERT_RAD = np.deg2rad(VERT_ANGLES_DEG)
SIN_VERT = np.sin(VERT_RAD)
COS_VERT = np.cos(VERT_RAD)

# 通道按仰角从低到高排序 (网格连面时找纵向相邻)
SORTED_CH = np.argsort(VERT_ANGLES_DEG)
# 反向映射: sorted_pos[原始ch] = 排序后位置
INV_SORTED = np.empty_like(SORTED_CH)
INV_SORTED[SORTED_CH] = np.arange(CHANNELS_PER_BLOCK)

# ── 可调参数 ──
AZ_BINS = 3600
NEAR_THRESHOLD = 5.0
NEAR_MIN = 0.1          # 近场盲区下限 (米)

# 阶段2: 时域去噪
K_MAD = 2.5              # MAD 倍数阈值
MIN_MAD_DIST = 50.0      # 最小剔除阈值 (距离单位, ≈12.5cm)
MIN_SAMPLES = 3           # 最少样本数才做统计

# 阶段3: 空间一致性
SPATIAL_BASE = 0.05       # 空间阈值基础 (米)
SPATIAL_SCALE = 0.03      # 每米距离增加的空间阈值
MIN_VALID_NEIGHBORS = 2   # 最少有效邻居数

# 阶段5: SOR
SOR_NB_NEIGHBORS = 20
SOR_STD_RATIO = 1.5

# 阶段6: 网格边长
EDGE_BASE = 0.08
EDGE_SCALE = 0.06
EDGE_CAP = 0.5

# Laplacian 平滑
SMOOTH_ITERATIONS = 3
SMOOTH_LAMBDA = 0.5


# ═══════════════════════════════════════════════════
# 阶段 1: 加载与帧分割
# ═══════════════════════════════════════════════════

def load_capture(path):
    """从 c32_capture.npz 加载数据，按帧切分返回。"""
    data = np.load(path)
    azimuth = data['azimuth']              # (N_total, 32) float64
    distance = data['distance']            # (N_total, 32) uint16
    intensity = data['intensity']          # (N_total, 32) uint8
    boundaries = data['frame_boundaries']  # (n_frames,) int64
    n_frames = int(data['n_frames'])

    frames = []
    for i in range(n_frames):
        start = boundaries[i]
        end = boundaries[i + 1] if i + 1 < n_frames else azimuth.shape[0]
        frames.append((
            azimuth[start:end],
            distance[start:end].astype(np.float64),
            intensity[start:end].astype(np.float64),
        ))
    print(f"  加载 {n_frames} 帧, 共 {azimuth.shape[0]} 行")
    return frames


# ═══════════════════════════════════════════════════
# 阶段 2: 时域去噪 — 中位数 + MAD 鲁棒剔除
# ═══════════════════════════════════════════════════

def temporal_denoise(frames):
    """逐 (az_bin, channel) 收集多帧距离值，用中位数+MAD 剔除离群帧。

    相比 c32_avg_mesh.py 的均值+σ 方法，中位数对离群值更鲁棒，
    MAD 不受极端值污染。
    """
    # 预分配收集缓冲区: (AZ_BINS, 32, max_samples)
    # 先扫一遍估算每个格子最多多少样本
    max_per_bin = len(frames) + 2  # 每帧每个 bin 通常只有 1 个样本
    dist_buf = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK, max_per_bin), dtype=np.float64)
    int_buf = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK, max_per_bin), dtype=np.float64)
    write_idx = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.int32)

    for f_az, f_dist, f_int in frames:
        az_bin = (f_az / 10.0).astype(np.int32) % AZ_BINS
        valid = f_dist > 0
        for ch in range(CHANNELS_PER_BLOCK):
            v = valid[:, ch]
            az_v = az_bin[v, ch]
            d_v = f_dist[v, ch]
            i_v = f_int[v, ch]
            for k in range(len(az_v)):
                az = az_v[k]
                wi = write_idx[az, ch]
                if wi < max_per_bin:
                    dist_buf[az, ch, wi] = d_v[k]
                    int_buf[az, ch, wi] = i_v[k]
                    write_idx[az, ch] = wi + 1

    # 中位数 + MAD 剔除
    avg_dist = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    avg_int = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    has_data = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=bool)
    sample_count = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.int32)
    total_rejected = 0
    total_samples = 0

    for az in range(AZ_BINS):
        for ch in range(CHANNELS_PER_BLOCK):
            n = write_idx[az, ch]
            if n == 0:
                continue
            vals = dist_buf[az, ch, :n]
            ivals = int_buf[az, ch, :n]
            total_samples += n

            if n < MIN_SAMPLES:
                avg_dist[az, ch] = np.mean(vals)
                avg_int[az, ch] = np.mean(ivals)
                has_data[az, ch] = True
                sample_count[az, ch] = n
                continue

            med = np.median(vals)
            mad = np.median(np.abs(vals - med))
            sigma_robust = 1.4826 * mad
            thresh = max(K_MAD * sigma_robust, MIN_MAD_DIST)

            keep = np.abs(vals - med) <= thresh
            n_keep = keep.sum()
            total_rejected += n - n_keep

            if n_keep > 0:
                avg_dist[az, ch] = np.mean(vals[keep])
                avg_int[az, ch] = np.mean(ivals[keep])
                has_data[az, ch] = True
                sample_count[az, ch] = n_keep

    pct = 100 * total_rejected / max(total_samples, 1)
    print(f"  时域剔除: {total_rejected}/{total_samples} ({pct:.1f}%)")
    print(f"  有效格子: {has_data.sum()}")
    return avg_dist, avg_int, has_data, sample_count


# ═══════════════════════════════════════════════════
# 阶段 3: 空间一致性检查
# ═══════════════════════════════════════════════════

def spatial_consistency_check(avg_dist, has_data):
    """在 (AZ_BINS, 32) 网格上检测空间不一致点。

    按仰角排序通道后，检查每个点的 4 邻域距离差异。
    如果与所有有效邻居的距离差都超过自适应阈值，标记为无效。
    """
    # 按仰角排序通道，使相邻通道在空间上也相邻
    dist_sorted = avg_dist[:, SORTED_CH]
    has_sorted = has_data[:, SORTED_CH].copy()

    dist_m = dist_sorted * DISTANCE_RESOLUTION
    # 自适应阈值 (米)
    spatial_thresh = SPATIAL_BASE + dist_m * SPATIAL_SCALE

    n_rejected = 0
    N_CH = CHANNELS_PER_BLOCK

    # 对每个有效点，检查 4 邻域
    for az in range(AZ_BINS):
        for sci in range(N_CH):
            if not has_sorted[az, sci]:
                continue
            d = dist_m[az, sci]
            th = spatial_thresh[az, sci]

            n_valid_neighbors = 0
            n_inconsistent = 0

            for daz, dch in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                naz = (az + daz) % AZ_BINS
                nch = sci + dch
                if nch < 0 or nch >= N_CH:
                    continue
                if not has_sorted[naz, nch]:
                    continue
                n_valid_neighbors += 1
                nd = dist_m[naz, nch]
                # 取两点阈值的较大值
                nth = spatial_thresh[naz, nch]
                max_th = max(th, nth)
                if abs(d - nd) > max_th:
                    n_inconsistent += 1

            # 与所有有效邻居都不一致 → 剔除
            if n_valid_neighbors >= MIN_VALID_NEIGHBORS and n_inconsistent == n_valid_neighbors:
                has_sorted[az, sci] = False
                n_rejected += 1

    # 映射回原始通道顺序
    has_data_out = has_data.copy()
    has_data_out[:, SORTED_CH] = has_sorted

    print(f"  空间一致性剔除: {n_rejected} 个点")
    return has_data_out


# ═══════════════════════════════════════════════════
# 阶段 4: 极坐标 → 笛卡尔转换
# ═══════════════════════════════════════════════════

def to_cartesian(avg_dist, has_data):
    """转换为 XYZ 坐标，保持 (AZ_BINS, 32) 网格形状。"""
    az_grid = np.arange(AZ_BINS)[:, None] * np.ones((1, CHANNELS_PER_BLOCK))
    theta = np.deg2rad(az_grid * 0.1)
    dist_m = avg_dist * DISTANCE_RESOLUTION

    xyz = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK, 3), dtype=np.float64)
    xyz[:, :, 0] = dist_m * COS_VERT[None, :] * np.sin(theta)
    xyz[:, :, 1] = dist_m * COS_VERT[None, :] * np.cos(theta)
    xyz[:, :, 2] = dist_m * SIN_VERT[None, :]

    # 近距离筛选
    dist_to_origin = np.linalg.norm(xyz, axis=2)
    near_valid = has_data & (dist_to_origin < NEAR_THRESHOLD) & (dist_to_origin > NEAR_MIN)

    n_total = has_data.sum()
    n_near = near_valid.sum()
    print(f"  有效点: {n_total}, 近距离 (<{NEAR_THRESHOLD}m): {n_near}")
    return xyz, near_valid, dist_to_origin


# ═══════════════════════════════════════════════════
# 阶段 5: SOR 空间去噪
# ═══════════════════════════════════════════════════

def spatial_outlier_removal(xyz, near_valid):
    """在笛卡尔空间用 SOR 做最终清理，返回更新后的 valid mask。"""
    xyz_sorted = xyz[:, SORTED_CH, :]
    valid_sorted = near_valid[:, SORTED_CH].copy()

    az_idx, ch_idx = np.where(valid_sorted)
    if len(az_idx) < SOR_NB_NEIGHBORS + 1:
        print("  SOR: 点数不足，跳过")
        near_valid_out = near_valid.copy()
        near_valid_out[:, SORTED_CH] = valid_sorted
        return near_valid_out

    pts = xyz_sorted[az_idx, ch_idx]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    _, ind = pcd.remove_statistical_outlier(
        nb_neighbors=SOR_NB_NEIGHBORS,
        std_ratio=SOR_STD_RATIO
    )

    keep_set = set(ind)
    n_removed = 0
    for i in range(len(az_idx)):
        if i not in keep_set:
            valid_sorted[az_idx[i], ch_idx[i]] = False
            n_removed += 1

    # 映射回原始通道顺序
    near_valid_out = near_valid.copy()
    near_valid_out[:, SORTED_CH] = valid_sorted

    print(f"  SOR 剔除: {n_removed} 个点, 剩余: {len(ind)}")
    return near_valid_out


# ═══════════════════════════════════════════════════
# 阶段 6a: 增强版网格拓扑面重建
# ═══════════════════════════════════════════════════

def build_enhanced_grid_mesh(xyz, near_valid, dist_to_origin):
    """网格拓扑连面 + 法线一致性过滤。"""
    N_CH = CHANNELS_PER_BLOCK

    xyz_sorted = xyz[:, SORTED_CH, :]
    valid_sorted = near_valid[:, SORTED_CH]
    dist_sorted = dist_to_origin[:, SORTED_CH]

    # 构建顶点索引网格
    grid_idx = -np.ones((AZ_BINS, N_CH), dtype=np.int32)
    valid_az, valid_sci = np.where(valid_sorted)
    grid_idx[valid_az, valid_sci] = np.arange(len(valid_az))
    verts = xyz_sorted[valid_az, valid_sci]
    vert_dist = dist_sorted[valid_az, valid_sci]
    print(f"  网格顶点: {len(verts)}")

    if len(verts) < 3:
        print("  [!] 有效点太少，无法建面")
        return o3d.geometry.TriangleMesh(), verts

    # 向量化生成三角面片
    az_range = np.arange(AZ_BINS)
    sci_range = np.arange(N_CH - 1)
    az_g, sci_g = np.meshgrid(az_range, sci_range, indexing='ij')
    az_g = az_g.ravel()
    sci_g = sci_g.ravel()
    az_next = (az_g + 1) % AZ_BINS

    i00 = grid_idx[az_g, sci_g]
    i01 = grid_idx[az_g, sci_g + 1]
    i10 = grid_idx[az_next, sci_g]
    i11 = grid_idx[az_next, sci_g + 1]

    def dist_sq(a_idx, b_idx):
        result = np.full(len(a_idx), np.inf)
        both = (a_idx >= 0) & (b_idx >= 0)
        if both.any():
            diff = verts[a_idx[both]] - verts[b_idx[both]]
            result[both] = np.sum(diff * diff, axis=1)
        return result

    def adaptive_edge_sq(i_a, i_b, i_c):
        thresh = np.full(len(i_a), 0.0)
        valid = (i_a >= 0) & (i_b >= 0) & (i_c >= 0)
        if valid.any():
            avg_d = (vert_dist[i_a[valid]] + vert_dist[i_b[valid]] + vert_dist[i_c[valid]]) / 3.0
            edge_limit = np.minimum(EDGE_BASE + avg_d * EDGE_SCALE, EDGE_CAP)
            thresh[valid] = edge_limit * edge_limit
        return thresh

    d00_10 = dist_sq(i00, i10)
    d00_01 = dist_sq(i00, i01)
    d10_01 = dist_sq(i10, i01)
    d01_11 = dist_sq(i01, i11)
    d10_11 = dist_sq(i10, i11)

    # 三角形 A: (i00, i10, i01)
    thresh_a = adaptive_edge_sq(i00, i10, i01)
    tri_a_ok = ((i00 >= 0) & (i10 >= 0) & (i01 >= 0) &
                (d00_10 < thresh_a) & (d00_01 < thresh_a) & (d10_01 < thresh_a))
    tri_a = np.column_stack((i00, i10, i01))[tri_a_ok]

    # 三角形 B: (i01, i10, i11)
    thresh_b = adaptive_edge_sq(i01, i10, i11)
    tri_b_ok = ((i01 >= 0) & (i10 >= 0) & (i11 >= 0) &
                (d10_01 < thresh_b) & (d01_11 < thresh_b) & (d10_11 < thresh_b))
    tri_b = np.column_stack((i01, i10, i11))[tri_b_ok]

    if len(tri_a) > 0 and len(tri_b) > 0:
        triangles = np.vstack([tri_a, tri_b])
    elif len(tri_a) > 0:
        triangles = tri_a
    elif len(tri_b) > 0:
        triangles = tri_b
    else:
        triangles = np.zeros((0, 3), dtype=np.int32)

    print(f"  初始面片: {len(triangles)}")

    # ── 法线一致性过滤 ──
    if len(triangles) > 0:
        v0 = verts[triangles[:, 0]]
        v1 = verts[triangles[:, 1]]
        v2 = verts[triangles[:, 2]]

        face_centers = (v0 + v1 + v2) / 3.0
        face_normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
        norms[norms < 1e-10] = 1.0
        face_normals /= norms

        # 从原点到面片中心的方向
        center_norms = np.linalg.norm(face_centers, axis=1, keepdims=True)
        center_norms[center_norms < 1e-10] = 1.0
        view_dirs = face_centers / center_norms

        # 法线与视线方向夹角余弦 (取绝对值)
        cos_angle = np.abs(np.sum(face_normals * view_dirs, axis=1))

        # 保留夹角 < 85° 的面片 (cos > 0.087)
        normal_ok = cos_angle > 0.087
        n_before = len(triangles)
        triangles = triangles[normal_ok]
        print(f"  法线过滤: {n_before} → {len(triangles)} 面片")

    mesh = o3d.geometry.TriangleMesh()
    if len(triangles) > 0:
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.3, 0.8, 0.3])
    else:
        print("  [!] 未生成面片")

    return mesh, verts


# ═══════════════════════════════════════════════════
# 阶段 6b: Poisson 重建 (可选)
# ═══════════════════════════════════════════════════

def poisson_reconstruct(xyz, near_valid, depth=8):
    """Poisson 曲面重建 — 全局光滑封闭曲面。
    适合墙壁/地面等大面积连续表面。
    """
    az_idx, ch_idx = np.where(near_valid)
    pts = xyz[az_idx, ch_idx]

    if len(pts) < 100:
        print("  [!] 点数不足，无法 Poisson 重建")
        return o3d.geometry.TriangleMesh(), pts

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    # 估计法线
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    # 法线朝向原点外侧
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
    pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, linear_fit=True
    )

    # 用密度裁剪低置信度区域
    densities = np.asarray(densities)
    density_thresh = np.quantile(densities, 0.05)
    vertices_to_remove = densities < density_thresh
    mesh.remove_vertices_by_mask(vertices_to_remove)

    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.3, 0.7, 0.9])
    n_tri = len(np.asarray(mesh.triangles))
    print(f"  Poisson 重建: {n_tri} 面片 (depth={depth})")
    return mesh, pts


# ═══════════════════════════════════════════════════
# 阶段 7: 可视化 + 导出
# ═══════════════════════════════════════════════════

def visualize(xyz, avg_int, has_data, mesh, export_path=None):
    """展示点云 + 网格，可选导出。"""
    if export_path:
        o3d.io.write_triangle_mesh(export_path, mesh)
        print(f"  网格已导出: {export_path}")

    az_idx, ch_idx = np.where(has_data)
    pts = xyz[az_idx, ch_idx]
    intensity = avg_int[az_idx, ch_idx]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    norm_int = intensity / max(intensity.max(), 1.0)
    colors = np.zeros((len(pts), 3))
    colors[:, 0] = norm_int
    colors[:, 1] = norm_int * 0.6
    colors[:, 2] = 1.0 - norm_int
    pcd.colors = o3d.utility.Vector3dVector(colors)

    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)

    vis = o3d.visualization.Visualizer()
    vis.create_window("C32 去噪重建结果", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.add_geometry(mesh)
    vis.add_geometry(coord)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.05, 0.05, 0.1])
    opt.point_size = 2.0

    vis.reset_view_point(True)
    print("[*] 展示中，关闭窗口退出")
    vis.run()
    vis.destroy_window()


# ═══════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="C32 点云去噪与曲面重建")
    default_input = Path(__file__).resolve().parents[1] / 'data' / 'captures' / 'c32_capture.npz'
    parser.add_argument('input', nargs='?', default=str(default_input),
                        help="输入 .npz 文件 (默认 data/captures/c32_capture.npz)")
    parser.add_argument('--poisson', action='store_true',
                        help="使用 Poisson 重建 (默认网格拓扑)")
    parser.add_argument('--export', type=str, default=None,
                        help="导出网格文件路径 (.ply/.obj)")
    parser.add_argument('--no-smooth', action='store_true',
                        help="禁用 Laplacian 网格平滑")
    parser.add_argument('--no-sor', action='store_true',
                        help="跳过 SOR 空间去噪")
    args = parser.parse_args()

    print("=" * 50)
    print("  镭神 C32 点云去噪与曲面重建")
    print(f"  输入: {args.input}")
    print(f"  重建: {'Poisson' if args.poisson else '网格拓扑'}")
    print("=" * 50)

    # 阶段 1
    print("\n[1/7] 加载数据...")
    frames = load_capture(args.input)

    # 阶段 2
    print("\n[2/7] 时域去噪 (中位数 + MAD)...")
    avg_dist, avg_int, has_data, sample_count = temporal_denoise(frames)

    # 阶段 3
    print("\n[3/7] 空间一致性检查...")
    has_data = spatial_consistency_check(avg_dist, has_data)

    # 阶段 4
    print("\n[4/7] 坐标转换 + 近距离筛选...")
    xyz, near_valid, dist_to_origin = to_cartesian(avg_dist, has_data)

    # 阶段 5
    if not args.no_sor:
        print("\n[5/7] SOR 空间去噪...")
        near_valid = spatial_outlier_removal(xyz, near_valid)
    else:
        print("\n[5/7] SOR 空间去噪... (已跳过)")

    # 阶段 6
    print("\n[6/7] 面重建...")
    if args.poisson:
        mesh, _ = poisson_reconstruct(xyz, near_valid)
    else:
        mesh, _ = build_enhanced_grid_mesh(xyz, near_valid, dist_to_origin)
        if not args.no_smooth and len(np.asarray(mesh.triangles)) > 0:
            mesh = mesh.filter_smooth_laplacian(
                number_of_iterations=SMOOTH_ITERATIONS,
                lambda_filter=SMOOTH_LAMBDA
            )
            mesh.compute_vertex_normals()
            mesh.paint_uniform_color([0.3, 0.8, 0.3])
            print(f"  Laplacian 平滑: {SMOOTH_ITERATIONS} 次迭代")

    # 阶段 7
    print("\n[7/7] 可视化...")
    visualize(xyz, avg_int, has_data, mesh, args.export)


if __name__ == '__main__':
    main()
