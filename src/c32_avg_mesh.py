"""镭神 C32 激光雷达 — 多帧平均 + 网格拓扑面重建
采集 N 帧，按(方位角bin, 通道)对齐平均，利用扫描网格拓扑直接连面。
依赖: pip install numpy open3d
用法: python src/c32_avg_mesh.py
"""

import socket, select, sys
import numpy as np
import open3d as o3d

# ── 雷达参数 ──
BLOCKS_PER_PACKET = 12
CHANNELS_PER_BLOCK = 32
BLOCK_SIZE = 100
DISTANCE_RESOLUTION = 0.0025

# C32 4.0 垂直角度表 — 按仰角排序的通道索引
VERT_ANGLES_DEG = np.array([
    -16, -8, 0, 8, -15, -7, 1, 9,
    -14, -6, 2, 10, -13, -5, 3, 11,
    -12, -4, 4, 12, -11, -3, 5, 13,
    -10, -2, 6, 14, -9, -1, 7, 15
], dtype=np.float64)
VERT_RAD = np.deg2rad(VERT_ANGLES_DEG)
SIN_VERT = np.sin(VERT_RAD)
COS_VERT = np.cos(VERT_RAD)
CH_INTERP = np.arange(CHANNELS_PER_BLOCK, dtype=np.float64) / CHANNELS_PER_BLOCK

# 通道按仰角从低到高排序 (用于网格连面时找"纵向相邻")
SORTED_CH = np.argsort(VERT_ANGLES_DEG)  # ch index sorted by elevation

# ── 配置 ──
NUM_FRAMES = 40
NEAR_THRESHOLD = 5.0
# 自适应边长: edge_max = BASE + 距离 * SCALE, 上限 CAP
EDGE_BASE = 0.08      # 最近处最小边长阈值 (米)
EDGE_SCALE = 0.06     # 每米距离增加的边长容许
EDGE_CAP = 0.5        # 边长上限 (米)


def parse_packet_raw(data):
    buf = np.frombuffer(data[:1200], dtype=np.uint8).reshape(BLOCKS_PER_PACKET, BLOCK_SIZE)
    block_az = buf[:, 2].astype(np.uint16) | (buf[:, 3].astype(np.uint16) << 8)
    az_diff = np.empty(BLOCKS_PER_PACKET, dtype=np.float64)
    az_diff[:-1] = block_az[1:].astype(np.float64) - block_az[:-1].astype(np.float64)
    az_diff[-1] = az_diff[-2] if BLOCKS_PER_PACKET > 1 else 0
    az_diff[az_diff < 0] += 36000
    azimuth = block_az[:, None].astype(np.float64) + CH_INTERP[None, :] * az_diff[:, None]
    azimuth = azimuth % 36000
    ch_data = buf[:, 4:100].reshape(BLOCKS_PER_PACKET, CHANNELS_PER_BLOCK, 3)
    raw_dist = ch_data[:, :, 0].astype(np.uint16) | (ch_data[:, :, 1].astype(np.uint16) << 8)
    intensity = ch_data[:, :, 2].astype(np.float64)
    return azimuth, raw_dist, intensity


def collect_frames(n_frames):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', 2368))
    sock.setblocking(False)

    frames = []
    frame_az, frame_dist, frame_int = [], [], []
    last_az = -1
    frame_count = 0
    print(f"[*] 监听 UDP 2368，采集 {n_frames} 帧...")

    while frame_count < n_frames:
        readable, _, _ = select.select([sock], [], [], 1.0)
        if not readable:
            continue
        try:
            data, _ = sock.recvfrom(2048)
        except Exception:
            continue
        if len(data) != 1212 or data[0] != 0xFF or data[1] != 0xEE:
            continue

        az, dist, inten = parse_packet_raw(data)
        cur_az = int(az[0, 0])
        if last_az >= 0 and cur_az < last_az and (last_az - cur_az) > 18000:
            if frame_az:
                frames.append((np.vstack(frame_az), np.vstack(frame_dist), np.vstack(frame_int)))
                frame_count += 1
                print(f"  [帧 {frame_count}/{n_frames}]")
            frame_az, frame_dist, frame_int = [], [], []
        frame_az.append(az)
        frame_dist.append(dist)
        frame_int.append(inten)
        last_az = cur_az

    sock.close()
    return frames


def average_frames(frames):
    """多帧鲁棒平均: 先算中位数，剔除偏离过大的测量，再取均值"""
    AZ_BINS = 3600

    # 第一遍: 收集每个 (az_bin, ch) 的所有距离值到列表
    # 用固定大小数组: (AZ_BINS, 32, N_FRAMES) 太大，改用 dict 收集
    # 但 40 帧 × ~900 packets × 12 blocks = ~430K 行，用 add.at 两遍更高效

    # Pass 1: 简单均值 (同之前)
    dist_sum = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    dist_sq_sum = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    int_sum = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    count = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.int32)

    for f_az, f_dist, f_int in frames:
        az_bin = (f_az / 10.0).astype(np.int32) % AZ_BINS
        valid = f_dist > 0
        for ch in range(CHANNELS_PER_BLOCK):
            v = valid[:, ch]
            az_v = az_bin[v, ch]
            d_v = f_dist[v, ch].astype(np.float64)
            np.add.at(dist_sum[:, ch], az_v, d_v)
            np.add.at(dist_sq_sum[:, ch], az_v, d_v * d_v)
            np.add.at(int_sum[:, ch], az_v, f_int[v, ch])
            np.add.at(count[:, ch], az_v, 1)

    has_data = count > 0
    rough_mean = np.zeros_like(dist_sum)
    rough_mean[has_data] = dist_sum[has_data] / count[has_data]

    # 计算标准差，用于剔除离群点
    variance = np.zeros_like(dist_sum)
    multi = count > 1
    variance[multi] = (dist_sq_sum[multi] / count[multi]) - (rough_mean[multi] ** 2)
    variance[variance < 0] = 0
    rough_std = np.sqrt(variance)
    # 剔除阈值: 2 倍标准差，最小 50 个距离单位 (≈12.5cm)
    reject_thresh = np.maximum(rough_std * 2.0, 50.0)

    # Pass 2: 剔除偏离均值超过阈值的测量，重新累加
    dist_sum2 = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    int_sum2 = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.float64)
    count2 = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK), dtype=np.int32)

    for f_az, f_dist, f_int in frames:
        az_bin = (f_az / 10.0).astype(np.int32) % AZ_BINS
        valid = f_dist > 0
        for ch in range(CHANNELS_PER_BLOCK):
            v = valid[:, ch]
            az_v = az_bin[v, ch]
            d_v = f_dist[v, ch].astype(np.float64)
            i_v = f_int[v, ch]
            # 剔除: |d - mean| > thresh
            mean_at = rough_mean[az_v, ch]
            thresh_at = reject_thresh[az_v, ch]
            keep = np.abs(d_v - mean_at) <= thresh_at
            az_k = az_v[keep]
            np.add.at(dist_sum2[:, ch], az_k, d_v[keep])
            np.add.at(int_sum2[:, ch], az_k, i_v[keep])
            np.add.at(count2[:, ch], az_k, 1)

    has_data2 = count2 > 0
    avg_dist = np.zeros_like(dist_sum2)
    avg_int = np.zeros_like(int_sum2)
    avg_dist[has_data2] = dist_sum2[has_data2] / count2[has_data2]
    avg_int[has_data2] = int_sum2[has_data2] / count2[has_data2]

    rejected = count.sum() - count2.sum()
    print(f"[*] 离群点剔除: {rejected} 个测量 ({100*rejected/max(count.sum(),1):.1f}%)")

    # 转 xyz — 保持 (3600, 32) 网格形状
    az_grid = np.arange(AZ_BINS)[:, None] * np.ones((1, CHANNELS_PER_BLOCK))
    theta = np.deg2rad(az_grid * 0.1)
    dist_m = avg_dist * DISTANCE_RESOLUTION

    xyz = np.zeros((AZ_BINS, CHANNELS_PER_BLOCK, 3), dtype=np.float64)
    xyz[:, :, 0] = dist_m * COS_VERT[None, :] * np.sin(theta)
    xyz[:, :, 1] = dist_m * COS_VERT[None, :] * np.cos(theta)
    xyz[:, :, 2] = dist_m * SIN_VERT[None, :]

    n_valid = has_data2.sum()
    print(f"[*] 平均后有效点数: {n_valid}")
    return xyz, avg_int, has_data2


def build_grid_mesh(xyz, has_data, near_threshold):
    """向量化网格拓扑连面: 自适应边长阈值 + 中值滤波后的平滑网格"""
    AZ_BINS = xyz.shape[0]
    N_CH = CHANNELS_PER_BLOCK

    xyz_sorted = xyz[:, SORTED_CH, :]
    has_sorted = has_data[:, SORTED_CH]

    dist_to_origin = np.linalg.norm(xyz_sorted, axis=2)
    near_valid = has_sorted & (dist_to_origin < near_threshold) & (dist_to_origin > 0)

    grid_idx = -np.ones((AZ_BINS, N_CH), dtype=np.int32)
    valid_az, valid_sci = np.where(near_valid)
    grid_idx[valid_az, valid_sci] = np.arange(len(valid_az))
    verts = xyz_sorted[valid_az, valid_sci]
    vert_dist = dist_to_origin[valid_az, valid_sci]  # 每个顶点到原点距离
    print(f"[*] 近距离网格顶点: {len(verts)}")

    if len(verts) < 3:
        print("[!] 近距离有效点太少")
        return o3d.geometry.TriangleMesh(), verts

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
        both_valid = (a_idx >= 0) & (b_idx >= 0)
        if both_valid.any():
            diff = verts[a_idx[both_valid]] - verts[b_idx[both_valid]]
            result[both_valid] = np.sum(diff * diff, axis=1)
        return result

    # 自适应边长阈值: 取四角中有效点的平均距离，按距离缩放
    def adaptive_edge_sq(i_a, i_b, i_c):
        """根据三角形三个顶点的平均距离计算边长阈值平方"""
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

    triangles = np.vstack([tri_a, tri_b]) if (len(tri_a) > 0 and len(tri_b) > 0) else \
                tri_a if len(tri_a) > 0 else tri_b if len(tri_b) > 0 else np.zeros((0, 3), dtype=np.int32)

    mesh = o3d.geometry.TriangleMesh()
    if len(triangles) > 0:
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.3, 0.8, 0.3])
        print(f"[*] 网格面重建完成: {len(triangles)} 个三角面片")
    else:
        print("[!] 未生成面片")
    return mesh, verts


def show(xyz, avg_int, has_data, mesh):
    """展示全部点云 + 近距离 mesh"""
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
    vis.create_window("C32 多帧平均 + 网格面重建", width=1280, height=720)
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


if __name__ == '__main__':
    print("=" * 50)
    print("  镭神 C32 多帧平均 + 网格拓扑面重建")
    print(f"  采集帧数: {NUM_FRAMES}")
    print(f"  面重建阈值: {NEAR_THRESHOLD}m")
    print(f"  边长: {EDGE_BASE}m + 距离×{EDGE_SCALE}, 上限 {EDGE_CAP}m")
    print("=" * 50)

    frames = collect_frames(NUM_FRAMES)
    if not frames:
        print("[!] 未采集到数据")
        sys.exit(1)

    xyz, avg_int, has_data = average_frames(frames)
    mesh, _ = build_grid_mesh(xyz, has_data, NEAR_THRESHOLD)
    show(xyz, avg_int, has_data, mesh)
