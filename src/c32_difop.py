"""
镭神 C32 DIFOP 设备包解析
监听 UDP 2369 端口，解析并打印雷达配置信息
用法: python src/c32_difop.py
"""

import socket
import struct
import select
import time

DIFOP_PORT = 2369
MSOP_PORT = 2368  # DIFOP 可能也从此端口发出
DIFOP_PAYLOAD_SIZE = 1206
MSOP_PAYLOAD_SIZE = 1212  # MSOP: 1200B 通道数据 + 12B 附加信息
DIFOP_HEADER = bytes([0xA5, 0xFF, 0x00, 0x5A, 0x11, 0x11, 0x55, 0x55])
MSOP_HEADER = bytes([0xFF, 0xEE])  # MSOP 数据块标识

# 型号 ID 映射 (MSOP payload offset 1199, 即 data[1211] 在无42B头时)
MODEL_MAP = {
    0x10: ("C16", "c16_vertical_angle"),
    0x20: ("C32 4.0", "c32_vertical_angle"),
    0x45: ("C32WP", "c32wp_vertical_angle"),
    0x46: ("C32W", "c32_70_vertical_angle"),
    0x47: ("C32WN", "c32wn_vertical_angle2"),
    0x48: ("C32WB", "c32wb_vertical_angle2"),
    0x64: ("C32 v5", "c32_v5_vertical_angle"),
}

def parse_difop(payload):
    """按用户手册 p28 字段定义解析 1206B DIFOP"""
    print("=" * 50)
    print("  C32 DIFOP 设备信息")
    print("=" * 50)

    # ── 0: 包头 (offset 0, 8B) ──
    print(f"包头: {payload[0:8].hex(' ').upper()}")

    # ── 1: 电机转速 (offset 8, 2B, big-endian) ──
    rpm = struct.unpack_from('>H', payload, 8)[0]
    hz = rpm / 60.0
    print(f"电机转速: {rpm} rpm ({hz:.1f} Hz)")

    # ── 2: 以太网配置1 (offset 10, 22B) ──
    print()
    print("-- 以太网配置1 (offset 10, 22B) --")
    lidar_ip = f"{payload[10]}.{payload[11]}.{payload[12]}.{payload[13]}"
    host_ip = f"{payload[14]}.{payload[15]}.{payload[16]}.{payload[17]}"
    print(f"  雷达 IP: {lidar_ip}")
    print(f"  主机 IP: {host_ip}")
    # 剩余 14 字节 (offset 18-31): MAC、端口、子网掩码等
    eth1_rest = payload[18:32]
    print(f"  其余字段: {eth1_rest.hex(' ').upper()}")

    # ── 3: 以太网配置2 (offset 32, 8B) ──
    eth2 = payload[32:40]
    print(f"  以太网配置2: {eth2.hex(' ').upper()}")

    # ── 4: 旋转/静止 (offset 40, 2B) ──
    motor_state = struct.unpack_from('>H', payload, 40)[0]
    state_str = {0x0000: "旋转", 0x0001: "静止"}.get(motor_state, f"未知(0x{motor_state:04X})")
    print(f"旋转状态: {state_str}")

    # ── 5: 预留 (offset 42, 2B) ──

    # ── 6: 时钟源选择 (offset 44, 2B) ──
    clock_src = struct.unpack_from('>H', payload, 44)[0]
    clock_str = {0: "GPS", 1: "NTP", 2: "PPS", 3: "内部计时"}.get(clock_src, f"未知({clock_src})")
    print(f"时钟源: {clock_str}")

    # ── 7: PPS对齐水平角度 (offset 46, 2B, 单位 0.01°) ──
    pps_angle = struct.unpack_from('>H', payload, 46)[0]
    print(f"PPS对齐角: {pps_angle * 0.01:.2f}°")

    # ── offset 48-51: 可能是其他配置 ──

    # ── 10: UTC时间 (offset 52, 6B) ──
    print()
    print("-- 时间信息 --")
    year = payload[52] + 2000
    month = payload[53]
    day = payload[54]
    hour = payload[55]
    minute = payload[56]
    second = payload[57]
    print(f"UTC: {year}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}")
    if month == 0 and day == 0:
        print("  (全零 = 未同步，无 GPS/NTP)")

    # ── 尾部信息 ──
    print()
    print("-- 设备信息 --")
    # 序列号区域 (靠近尾部的 ASCII 字符串)
    sn_start = 1174
    if len(payload) > sn_start + 12:
        sn_bytes = payload[sn_start:sn_start + 12]
        sn_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in sn_bytes)
        print(f"序列号区域: {sn_str}")

    # ── 29: 包尾 (offset 1204, 2B) ──
    tail = payload[-2:]
    expected_tail = "0FF0"
    actual_tail = tail.hex().upper()
    print(f"包尾: {actual_tail} {'OK' if actual_tail == expected_tail else '异常!'}")

    # ── 原始 hex dump ──
    print()
    print("-- 原始数据 (前64字节) --")
    for i in range(0, 64, 16):
        hex_str = ' '.join(f'{payload[i+j]:02X}' for j in range(16) if i+j < len(payload))
        ascii_str = ''.join(chr(payload[i+j]) if 32 <= payload[i+j] < 127 else '.' for j in range(16) if i+j < len(payload))
        print(f"  [{i:4d}] {hex_str}  {ascii_str}")

    print()
    print("-- 原始数据 (尾部32字节) --")
    tail_start = len(payload) - 32
    for i in range(tail_start, len(payload), 16):
        hex_str = ' '.join(f'{payload[i+j]:02X}' for j in range(16) if i+j < len(payload))
        ascii_str = ''.join(chr(payload[i+j]) if 32 <= payload[i+j] < 127 else '.' for j in range(16) if i+j < len(payload))
        print(f"  [{i:4d}] {hex_str}  {ascii_str}")

    print("=" * 50)


def main():
    # DIFOP 可能从 2368 或 2369 发出，两个都监听
    ports = [MSOP_PORT, DIFOP_PORT]
    socks = []
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', port))
        sock.setblocking(False)
        socks.append(sock)

    print(f"[*] 监听端口 {MSOP_PORT} 和 {DIFOP_PORT} ...")
    print("[*] 等待 DIFOP 设备包 (超时 10s) ...")

    deadline = time.time() + 10.0
    found_difop = False
    found_msop = False

    while time.time() < deadline and not (found_difop and found_msop):
        timeout = max(0, deadline - time.time())
        readable, _, _ = select.select(socks, [], [], timeout)
        for sock in readable:
            data, addr = sock.recvfrom(2048)

            # DIFOP 包
            if not found_difop and len(data) >= 8 and data[:8] == DIFOP_HEADER:
                print(f"[*] 收到来自 {addr[0]}:{addr[1]} 的 DIFOP 包, {len(data)} 字节")
                parse_difop(data)
                found_difop = True

            # MSOP 包: 1212 字节，前两字节是 FF EE (第一个 block 的标识)
            if not found_msop and len(data) == MSOP_PAYLOAD_SIZE and data[0:2] == MSOP_HEADER:
                print(f"\n[*] 收到来自 {addr[0]}:{addr[1]} 的 MSOP 包, {len(data)} 字节")
                print("-- MSOP 型号检测 --")
                # 型号 ID 在 payload 最后一个字节 (offset 1211)
                model_id = data[1211]
                model_info = MODEL_MAP.get(model_id, None)
                if model_info:
                    print(f"  型号 ID: 0x{model_id:02X} -> {model_info[0]} (角度表: {model_info[1]})")
                else:
                    print(f"  型号 ID: 0x{model_id:02X} (未知型号)")

                # 回波模式 (offset 1210)
                echo_byte = data[1210]
                echo_str = "双回波" if echo_byte == 0x39 else "单回波"
                print(f"  回波模式: {echo_str} (0x{echo_byte:02X})")

                # 打印 MSOP 尾部 12 字节 (时间戳 + 型号区域)
                print("-- MSOP 尾部原始数据 (最后12字节: 6B UTC + 4B ns + 1B echo + 1B model) --")
                tail_start = 1200
                hex_str = ' '.join(f'{data[tail_start+j]:02X}' for j in range(12))
                print(f"  [{tail_start}] {hex_str}")
                found_msop = True

    if not found_difop:
        print("[!] 超时，未收到 DIFOP 包")
    if not found_msop:
        print("[!] 超时，未收到 MSOP 包")
    if not found_difop or not found_msop:
        print("    请检查:")
        print("    1. 雷达是否已上电")
        print("    2. 网线是否连接")
        print("    3. 主机 IP 是否在 192.168.1.x 网段")
        print("    4. 防火墙是否放行 UDP 2368/2369")

    for s in socks:
        s.close()


if __name__ == '__main__':
    main()
