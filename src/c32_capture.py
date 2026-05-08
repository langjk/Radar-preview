"""镭神 C32 — 采集原始帧数据并保存到本地
采集 N 帧 MSOP 原始数据，保存为 .npz 文件供离线调试。
依赖: pip install numpy
用法: python src/c32_capture.py [帧数] [输出文件]
"""

import socket, select, sys, time
from pathlib import Path
import numpy as np

BLOCKS_PER_PACKET = 12
CHANNELS_PER_BLOCK = 32
BLOCK_SIZE = 100
CH_INTERP = np.arange(CHANNELS_PER_BLOCK, dtype=np.float64) / CHANNELS_PER_BLOCK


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
    intensity = ch_data[:, :, 2].astype(np.uint8)
    return azimuth, raw_dist, intensity


def capture(n_frames, output_path):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', 2368))
    sock.setblocking(False)

    all_az = []
    all_dist = []
    all_int = []
    frame_boundaries = []  # 每帧起始行索引

    frame_az, frame_dist, frame_int = [], [], []
    last_az = -1
    frame_count = 0
    row_offset = 0

    print(f"[*] 监听 UDP 2368，采集 {n_frames} 帧...")
    t0 = time.time()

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
                f_az = np.vstack(frame_az)
                f_dist = np.vstack(frame_dist)
                f_int = np.vstack(frame_int)
                frame_boundaries.append(row_offset)
                all_az.append(f_az)
                all_dist.append(f_dist)
                all_int.append(f_int)
                row_offset += f_az.shape[0]
                frame_count += 1
                if frame_count % 20 == 0 or frame_count == n_frames:
                    elapsed = time.time() - t0
                    print(f"  [{frame_count}/{n_frames}] {elapsed:.1f}s")
            frame_az, frame_dist, frame_int = [], [], []

        frame_az.append(az)
        frame_dist.append(dist)
        frame_int.append(inten)
        last_az = cur_az

    sock.close()

    # 合并保存
    merged_az = np.vstack(all_az)       # (N_total_blocks, 32) float64
    merged_dist = np.vstack(all_dist)   # (N_total_blocks, 32) uint16
    merged_int = np.vstack(all_int)     # (N_total_blocks, 32) uint8
    boundaries = np.array(frame_boundaries, dtype=np.int64)

    np.savez_compressed(
        output_path,
        azimuth=merged_az,
        distance=merged_dist,
        intensity=merged_int,
        frame_boundaries=boundaries,
        n_frames=frame_count
    )

    elapsed = time.time() - t0
    size_mb = merged_az.nbytes + merged_dist.nbytes + merged_int.nbytes
    print(f"[*] 采集完成: {frame_count} 帧, {merged_az.shape[0]} 行")
    print(f"[*] 原始数据: {size_mb/1e6:.1f} MB")
    print(f"[*] 耗时: {elapsed:.1f}s")
    print(f"[*] 已保存: {output_path}")


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    default_output = Path(__file__).resolve().parents[1] / 'data' / 'captures' / 'c32_capture.npz'
    out = sys.argv[2] if len(sys.argv) > 2 else str(default_output)
    print("=" * 50)
    print(f"  镭神 C32 数据采集")
    print(f"  帧数: {n}")
    print(f"  输出: {out}")
    print("=" * 50)
    capture(n, out)
