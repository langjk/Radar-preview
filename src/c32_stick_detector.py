"""
镭神 C32 激光雷达点云实时采集 + 高反光贴纸探测
目标: 直径5cm，长140cm的棍子，上面贴有4个高反光靶标
依赖: pip install numpy open3d
用法: python src/c32_stick_detector.py
"""

import socket
import struct
import select
import numpy as np
import open3d as o3d
import threading
import time

# ── 雷达参数 ──
MSOP_PORT = 2368

BLOCKS_PER_PACKET = 12
CHANNELS_PER_BLOCK = 32
BLOCK_SIZE = 100

DISTANCE_RESOLUTION = 0.0025

VERTICAL_ANGLES_RAD = np.deg2rad(np.array([
    -16, -8, 0, 8, -15, -7, 1, 9,
    -14, -6, 2, 10, -13, -5, 3, 11,
    -12, -4, 4, 12, -11, -3, 5, 13,
    -10, -2, 6, 14, -9, -1, 7, 15
], dtype=np.float64))

SIN_VERT = np.sin(VERTICAL_ANGLES_RAD)
COS_VERT = np.cos(VERTICAL_ANGLES_RAD)

CH_INTERP = np.arange(CHANNELS_PER_BLOCK, dtype=np.float64) / CHANNELS_PER_BLOCK

def parse_packet(data):
    buf = np.frombuffer(data[:1200], dtype=np.uint8).reshape(BLOCKS_PER_PACKET, BLOCK_SIZE)
    block_az = buf[:, 2].astype(np.uint16) | (buf[:, 3].astype(np.uint16) << 8)

    az_diff = np.empty(BLOCKS_PER_PACKET, dtype=np.float64)
    az_diff[:-1] = block_az[1:].astype(np.float64) - block_az[:-1].astype(np.float64)
    az_diff[-1] = az_diff[-2]
    az_diff[az_diff < 0] += 36000

    ch_data = buf[:, 4:100].reshape(BLOCKS_PER_PACKET, CHANNELS_PER_BLOCK, 3)
    raw_dist = ch_data[:, :, 0].astype(np.uint16) | (ch_data[:, :, 1].astype(np.uint16) << 8)
    intensity = ch_data[:, :, 2].astype(np.float64)

    distance = raw_dist.astype(np.float64) * DISTANCE_RESOLUTION

    azimuth = block_az[:, None].astype(np.float64) + CH_INTERP[None, :] * az_diff[:, None]
    azimuth = azimuth % 36000
    theta = np.deg2rad(azimuth * 0.01)

    cos_alpha = COS_VERT[None, :]
    sin_alpha = SIN_VERT[None, :]
    x = distance * cos_alpha * np.sin(theta)
    y = distance * cos_alpha * np.cos(theta)
    z = distance * sin_alpha

    valid = raw_dist > 0
    x = x[valid]
    y = y[valid]
    z = z[valid]
    intensity_out = intensity[valid]

    if len(x) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    return np.column_stack((x, y, z)), intensity_out

def get_rotation_matrix_from_vectors(vec1, vec2):
    """计算将 vec1 旋转到 vec2 的旋转矩阵"""
    a, b = (vec1 / np.linalg.norm(vec1)).reshape(3), (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    if s < 1e-6:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + np.dot(vx, vx) * ((1 - c) / (s**2))
    return R

class StickDetector:
    def __init__(self, intensity_threshold=180):
        # 强度阈值，根据反光贴实际效果可微调，越高过滤噪点越强
        self.intensity_threshold = intensity_threshold
        self.lock = threading.Lock()
        self.cloud_buffer = np.zeros((0, 3))
        self.intensity_buffer = np.zeros(0)
        self.running = True
        
        # 棍子的物理参数（米）
        self.stick_length = 1.40
        self.stick_radius = 0.025

    def receive_loop(self):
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

        while self.running:
            readable, _, _ = select.select(socks, [], [], 0.5)
            for sock in readable:
                try:
                    data, _ = sock.recvfrom(2048)
                except Exception:
                    continue

                if len(data) != 1212 or data[0] != 0xFF or data[1] != 0xEE:
                    continue

                pts, ints = parse_packet(data)
                if len(pts) == 0:
                    continue

                cur_az = struct.unpack_from('<H', data, 2)[0]
                if last_az >= 0 and cur_az < last_az and (last_az - cur_az) > 18000:
                    if frame_points:
                        all_pts = np.vstack(frame_points)
                        all_ints = np.concatenate(frame_intensities)
                        with self.lock:
                            self.cloud_buffer = all_pts
                            self.intensity_buffer = all_ints
                    frame_points = []
                    frame_intensities = []

                frame_points.append(pts)
                frame_intensities.append(ints)
                last_az = cur_az

        sock1.close()
        sock2.close()

    def run(self):
        recv_thread = threading.Thread(target=self.receive_loop, daemon=True)
        recv_thread.start()

        vis = o3d.visualization.Visualizer()
        vis.create_window("C32 高反光棍子实时探测", width=1280, height=720)

        pcd = o3d.geometry.PointCloud()
        vis.add_geometry(pcd)
        
        # 初始化棍子的圆柱体模型 (先保存基准顶点和面，初始不显示)
        stick_mesh_base = o3d.geometry.TriangleMesh.create_cylinder(radius=self.stick_radius, height=self.stick_length)
        stick_vertices_base = np.asarray(stick_mesh_base.vertices).copy()
        stick_triangles_base = np.asarray(stick_mesh_base.triangles).copy()
        
        stick_mesh = o3d.geometry.TriangleMesh()
        vis.add_geometry(stick_mesh)

        opt = vis.get_render_option()
        opt.background_color = np.array([0.05, 0.05, 0.1])
        opt.point_size = 2.0

        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        vis.add_geometry(coord)

        first_frame = True
        print("[*] 等待雷达数据...")

        while self.running:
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
                self.cloud_buffer = np.zeros((0, 3))
                self.intensity_buffer = np.zeros(0)

            # 刷新点云，高反光贴纸在点云中会显示为亮橙/红色
            pcd.points = o3d.utility.Vector3dVector(pts)
            norm_int = ints / 255.0
            colors = np.zeros((len(pts), 3))
            colors[:, 0] = norm_int
            colors[:, 1] = norm_int * 0.6
            colors[:, 2] = 1.0 - norm_int
            pcd.colors = o3d.utility.Vector3dVector(colors)
            vis.update_geometry(pcd)

            # --- 棍子探测逻辑 ---
            # 1. 过滤高强度点（靶标）
            mask = ints > self.intensity_threshold
            target_pts = pts[mask]
            
            stick_found = False
            if len(target_pts) >= 4:
                # 2. 对高反光点使用 DBSCAN 聚类去噪
                target_pcd = o3d.geometry.PointCloud()
                target_pcd.points = o3d.utility.Vector3dVector(target_pts)
                labels = np.array(target_pcd.cluster_dbscan(eps=0.2, min_points=3))
                
                valid_pts = []
                if labels.max() >= 0:
                    for i in range(labels.max() + 1):
                        cluster_mask = labels == i
                        cluster_pts = target_pts[cluster_mask]
                        # 过滤非靶标的极小噪点或巨大的高反光面
                        if 3 <= len(cluster_pts) <= 150:
                            valid_pts.append(cluster_pts)
                
                if len(valid_pts) > 0:
                    valid_pts = np.vstack(valid_pts)
                    mean_pt = np.mean(valid_pts, axis=0)
                    centered_pts = valid_pts - mean_pt
                    
                    if len(centered_pts) >= 4:
                        # 3. 使用 SVD 计算这四个高反光簇分布的主方向（即棍子的轴线）
                        uu, dd, vv = np.linalg.svd(centered_pts)
                        dir_vec = vv[0] 
                        
                        # 4. 将高反光点投影到轴线上，粗略估计棍子长度分布跨度
                        projs = np.dot(centered_pts, dir_vec)
                        min_p = np.min(projs)
                        max_p = np.max(projs)
                        length = max_p - min_p
                        
                        # 允许长度存在一定误差，因为两端的靶标不可能贴在绝对的顶点，且点云分布稀疏
                        # 大概在 0.8米 ~ 1.8米 跨度的组合都认定为那根棍子
                        if 0.8 < length < 1.8:
                            stick_found = True
                            # 估算棍子的实际中心点
                            stick_center = mean_pt + dir_vec * (min_p + max_p) / 2
                            
                            # 圆柱体默认朝向 Z 轴，计算旋转矩阵使其对齐主方向
                            R = get_rotation_matrix_from_vectors(np.array([0, 0, 1]), dir_vec)
                            
                            # 应用旋转和平移到圆柱体网格
                            new_vertices = stick_vertices_base.copy()
                            new_vertices = np.dot(new_vertices, R.T)
                            new_vertices += stick_center
                            
                            stick_mesh.vertices = o3d.utility.Vector3dVector(new_vertices)
                            stick_mesh.triangles = o3d.utility.Vector3iVector(stick_triangles_base)
                            stick_mesh.compute_vertex_normals()
            
            if stick_found:
                stick_mesh.paint_uniform_color([1.0, 0.0, 0.0]) # 探测成功，显示红色模型
            else:
                # 没探测到则清空模型，避免影响视角
                stick_mesh.clear()
                
            vis.update_geometry(stick_mesh)

            if first_frame:
                vis.reset_view_point(True)
                first_frame = False

        vis.destroy_window()
        print("[*] 已退出")

if __name__ == '__main__':
    print("=" * 50)
    print("  镭神 C32 高反光棍子探测器")
    print("  目标: 140cm x 5cm 贴有高反光靶标的棍子")
    print("=" * 50)
    # 若环境亮度不同导致反光贴点云强度不够或噪点太多，可调整 intensity_threshold (例如 150~220)
    detector = StickDetector(intensity_threshold=180)
    detector.run()
