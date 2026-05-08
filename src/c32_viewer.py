"""
镭神 C32 激光雷达点云实时采集 + 近距离面重建
依赖: pip install numpy open3d
用法: python src/c32_viewer.py
"""

import socket
import struct
import select
import numpy as np
import open3d as o3d
import threading
import time

# ── 雷达参数 ──
MSOP_PORT = 2368  # MSOP 从雷达 2369 端口发出，本机在 2368 上也能收到

BLOCKS_PER_PACKET = 12
CHANNELS_PER_BLOCK = 32
BLOCK_SIZE = 100  # 2B flag + 2B azimuth + 32*3B channels

# 距离分辨率: 手册 6.3 距离单位 0.25cm = 0.0025m
DISTANCE_RESOLUTION = 0.0025

# C32 均匀 1° 垂直角度表 (手册 6.1 表 6.1)
VERTICAL_ANGLES_RAD = np.deg2rad(np.array([
    -16, -8, 0, 8, -15, -7, 1, 9,
    -14, -6, 2, 10, -13, -5, 3, 11,
    -12, -4, 4, 12, -11, -3, 5, 13,
    -10, -2, 6, 14, -9, -1, 7, 15
], dtype=np.float64))

# 预计算 sin/cos 垂直角
SIN_VERT = np.sin(VERTICAL_ANGLES_RAD)
COS_VERT = np.cos(VERTICAL_ANGLES_RAD)

# 通道插值系数 [0/32, 1/32, ..., 31/32]
CH_INTERP = np.arange(CHANNELS_PER_BLOCK, dtype=np.float64) / CHANNELS_PER_BLOCK


def parse_packet(data):
    """向量化解析 1212B MSOP payload，返回 (N,3) xyz 和 (N,) intensity"""
    buf = np.frombuffer(data[:1200], dtype=np.uint8).reshape(BLOCKS_PER_PACKET, BLOCK_SIZE)

    # 提取 12 个 block 的方位角 (offset 2-3, little-endian)
    block_az = buf[:, 2].astype(np.uint16) | (buf[:, 3].astype(np.uint16) << 8)  # (12,)

    # 计算块间方位角差
    az_diff = np.empty(BLOCKS_PER_PACKET, dtype=np.float64)
    az_diff[:-1] = block_az[1:].astype(np.float64) - block_az[:-1].astype(np.float64)
    az_diff[-1] = az_diff[-2]
    az_diff[az_diff < 0] += 36000

    # 提取 32 通道数据: 每通道 3 字节 (距离低, 距离高, 强度)
    ch_data = buf[:, 4:100].reshape(BLOCKS_PER_PACKET, CHANNELS_PER_BLOCK, 3)  # (12, 32, 3)
    raw_dist = ch_data[:, :, 0].astype(np.uint16) | (ch_data[:, :, 1].astype(np.uint16) << 8)  # (12, 32)
    intensity = ch_data[:, :, 2].astype(np.float64)  # (12, 32)

    # 距离 (米)
    distance = raw_dist.astype(np.float64) * DISTANCE_RESOLUTION  # (12, 32)

    # 水平角插值 (手册 6.2): θ = block_az + ch_index * az_diff / 32
    azimuth = block_az[:, None].astype(np.float64) + CH_INTERP[None, :] * az_diff[:, None]  # (12, 32)
    azimuth = azimuth % 36000
    theta = np.deg2rad(azimuth * 0.01)  # (12, 32)

    # 极坐标 -> 笛卡尔 (手册 6.4)
    cos_alpha = COS_VERT[None, :]  # (1, 32)
    sin_alpha = SIN_VERT[None, :]  # (1, 32)
    x = distance * cos_alpha * np.sin(theta)
    y = distance * cos_alpha * np.cos(theta)
    z = distance * sin_alpha

    # 过滤距离为 0 的无效点
    valid = raw_dist > 0
    x = x[valid]
    y = y[valid]
    z = z[valid]
    intensity_out = intensity[valid]

    if len(x) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    return np.column_stack((x, y, z)), intensity_out


class C32Viewer:
    def __init__(self, near_threshold=5.0):
        self.near_threshold = near_threshold
        self.lock = threading.Lock()
        self.cloud_buffer = np.zeros((0, 3))
        self.intensity_buffer = np.zeros(0)
        self.running = True

    def receive_loop(self):
        """UDP 接收线程 - 同时监听 2368 和 2369"""
        sock1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock1.bind(('0.0.0.0', 2368))
        sock1.setblocking(False)

        sock2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock2.bind(('0.0.0.0', 2369))
        sock2.setblocking(False)

        socks = [sock1, sock2]
        print("[*] 同时监听 UDP 端口 2368 和 2369 ...")

        frame_points = []
        frame_intensities = []
        last_az = -1
        frame_count = 0

        while self.running:
            readable, _, _ = select.select(socks, [], [], 0.5)
            for sock in readable:
                try:
                    data, _ = sock.recvfrom(2048)
                except Exception:
                    continue

                # 只处理 MSOP 包: 1212 字节, header FF EE
                if len(data) != 1212 or data[0] != 0xFF or data[1] != 0xEE:
                    continue

                pts, ints = parse_packet(data)
                if len(pts) == 0:
                    continue

                # 检测一圈结束: 方位角回绕
                cur_az = struct.unpack_from('<H', data, 2)[0]
                if last_az >= 0 and cur_az < last_az and (last_az - cur_az) > 18000:
                    if frame_points:
                        all_pts = np.vstack(frame_points)
                        all_ints = np.concatenate(frame_intensities)
                        with self.lock:
                            self.cloud_buffer = all_pts
                            self.intensity_buffer = all_ints
                        frame_count += 1
                        if frame_count <= 3:
                            print(f"  [帧 {frame_count}] {len(all_pts)} 点")
                    frame_points = []
                    frame_intensities = []

                frame_points.append(pts)
                frame_intensities.append(ints)
                last_az = cur_az

        sock1.close()
        sock2.close()

    def run(self):
        """主循环: 启动接收线程 + Open3D 可视化"""
        recv_thread = threading.Thread(target=self.receive_loop, daemon=True)
        recv_thread.start()

        vis = o3d.visualization.Visualizer()
        vis.create_window("C32 点云", width=1280, height=720)

        pcd = o3d.geometry.PointCloud()
        mesh = o3d.geometry.TriangleMesh()
        vis.add_geometry(pcd)
        vis.add_geometry(mesh)

        opt = vis.get_render_option()
        opt.background_color = np.array([0.05, 0.05, 0.1])
        opt.point_size = 2.0

        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        vis.add_geometry(coord)

        first_frame = True
        mesh_frame_counter = 0
        MESH_EVERY_N = 30  # 每 10 帧做一次面重建，避免卡顿
        MESH_DOWNSAMPLE = 0.05  # 面重建前体素降采样尺寸(米)
        print("[*] 等待雷达数据...")
        print("[*] 按 M 键切换面重建开关")

        enable_mesh = True

        while self.running:
            # 必须持续 poll 否则窗口卡死
            if not vis.poll_events():
                self.running = False
                break
            vis.update_renderer()

            with self.lock:
                pts = self.cloud_buffer
                ints = self.intensity_buffer
                if len(pts) == 0:
                    time.sleep(0.005)
                    continue
                # 取走数据后清空，避免重复渲染同一帧
                self.cloud_buffer = np.zeros((0, 3))
                self.intensity_buffer = np.zeros(0)

            # 更新点云
            pcd.points = o3d.utility.Vector3dVector(pts)

            norm_int = ints / 255.0
            colors = np.zeros((len(pts), 3))
            colors[:, 0] = norm_int
            colors[:, 1] = norm_int * 0.6
            colors[:, 2] = 1.0 - norm_int
            pcd.colors = o3d.utility.Vector3dVector(colors)

            # 近距离面重建 (每 N 帧, 先聚类再对每个簇做 alpha shape)
            mesh_frame_counter += 1
            if enable_mesh and mesh_frame_counter >= MESH_EVERY_N:
                mesh_frame_counter = 0
                dists = np.linalg.norm(pts, axis=1)
                near_mask = dists < self.near_threshold
                near_pts = pts[near_mask]

                mesh.clear()
                if len(near_pts) > 100:
                    near_pcd = o3d.geometry.PointCloud()
                    near_pcd.points = o3d.utility.Vector3dVector(near_pts)
                    near_pcd = near_pcd.voxel_down_sample(MESH_DOWNSAMPLE)

                    # DBSCAN 聚类: 把不同物体分开，避免跨物体连面
                    labels = np.array(near_pcd.cluster_dbscan(eps=0.3, min_points=10))
                    if len(labels) > 0 and labels.max() >= 0:
                        all_verts = []
                        all_tris = []
                        vert_offset = 0
                        for cid in range(labels.max() + 1):
                            cmask = labels == cid
                            if cmask.sum() < 50:
                                continue
                            cluster_pcd = near_pcd.select_by_index(np.where(cmask)[0])
                            try:
                                cmesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                                    cluster_pcd, alpha=0.15
                                )
                                if len(cmesh.triangles) == 0:
                                    continue
                                cmesh.compute_vertex_normals()
                                verts = np.asarray(cmesh.vertices)
                                tris = np.asarray(cmesh.triangles) + vert_offset
                                all_verts.append(verts)
                                all_tris.append(tris)
                                vert_offset += len(verts)
                            except Exception:
                                pass
                        if all_verts:
                            merged_v = np.vstack(all_verts)
                            merged_t = np.vstack(all_tris)
                            mesh.vertices = o3d.utility.Vector3dVector(merged_v)
                            mesh.triangles = o3d.utility.Vector3iVector(merged_t)
                            mesh.compute_vertex_normals()
                            mesh.paint_uniform_color([0.3, 0.8, 0.3])
                vis.update_geometry(mesh)
            elif not enable_mesh and mesh_frame_counter == 1:
                mesh.clear()
                vis.update_geometry(mesh)

            vis.update_geometry(pcd)

            if first_frame:
                vis.reset_view_point(True)
                first_frame = False

        vis.destroy_window()
        print("[*] 已退出")


if __name__ == '__main__':
    print("=" * 50)
    print("  镭神 C32 点云查看器")
    print("  近距离面重建阈值: 5.0m")
    print("=" * 50)
    viewer = C32Viewer(near_threshold=5.0)
    viewer.run()
