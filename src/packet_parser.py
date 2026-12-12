"""
Packet-level parsing of TShark's tab-separated field output.

This module deals with INDIVIDUAL PACKETS only. Flow-level aggregation lives in
flow_builder.py and the ML models never see raw packets.
"""
from __future__ import annotations

from dataclasses import dataclass


TSHARK_FIELDS = [
    "frame.time_epoch",
    "frame.len",
    "ip.src", "ip.dst",
    "ipv6.src", "ipv6.dst",
    "ip.proto",
    "ipv6.nxt",
    "tcp.srcport", "tcp.dstport",
    "udp.srcport", "udp.dstport",
    "tcp.flags",
    "tcp.len",
    "udp.length",
    "ip.len",
    "ip.hdr_len",
    "ipv6.plen",
]

N_FIELDS = len(TSHARK_FIELDS)

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_PSH = 0x08
TCP_ACK = 0x10
TCP_URG = 0x20


@dataclass(slots=True)
class Packet:
    ts: float
    length: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: str
    flags: int
    payload: int


def _int(text: str, default: int = 0, base: int = 10) -> int:
    try:
        return int(text, base) if text else default
    except (ValueError, TypeError):
        return default


def parse_line(line: str) -> Packet | None:
    return PacketParser().parse(line)


class PacketParser:
    """Parse TShark tab-separated packet records."""

    def __init__(self) -> None:
        self.parsed = 0
        self.non_ip = 0
        self.other_proto = 0
        self.malformed = 0

    def parse(self, line: str) -> Packet | None:
        line = line.rstrip("\r\n")

        if not line:
            return None

        f = line.split("\t")

        if len(f) < N_FIELDS:
            f.extend([""] * (N_FIELDS - len(f)))

        try:
            ts = float(f[0])
        except (ValueError, IndexError):
            self.malformed += 1
            return None
        length = _int(f[1])

        src = f[2] or f[4]
        dst = f[3] or f[5]

        if not src or not dst:
            self.non_ip += 1
            return None

        ip_proto = _int(f[6], -1)
        ipv6_proto = _int(f[7], -1)

        # Prefer transport-layer fields when available.
        # This helps identify TCP/UDP even when IPv6 extension
        # headers are present.
        if f[8] or f[9]:
            proto_num = 6
        elif f[10] or f[11]:
            proto_num = 17
        elif ip_proto >= 0:
            proto_num = ip_proto
        else:
            proto_num = ipv6_proto

        if proto_num == 6:
            sport = _int(f[8])
            dport = _int(f[9])
            flags = _int(f[12], 0, 16)

            tcp_payload = _int(f[13], -1)

            if tcp_payload >= 0:
                payload = tcp_payload
            else:
                ip_len = _int(f[15], -1)
                ip_hdr = _int(f[16], -1)
                ipv6_len = _int(f[17], -1)

                if ip_len > 0 and ip_hdr >= 0:
                    payload = max(ip_len - ip_hdr - 20, 0)
                elif ipv6_len >= 0:
                    payload = max(ipv6_len - 20, 0)
                else:
                    payload = 0

            proto = "TCP"

        elif proto_num == 17:
            sport = _int(f[10])
            dport = _int(f[11])
            flags = 0

            udp_length = _int(f[14], -1)

            if udp_length >= 0:
                payload = max(udp_length - 8, 0)
            else:
                ip_len = _int(f[15], -1)
                ip_hdr = _int(f[16], -1)
                ipv6_len = _int(f[17], -1)

                if ip_len > 0 and ip_hdr >= 0:
                    payload = max(ip_len - ip_hdr - 8, 0)
                elif ipv6_len >= 0:
                    payload = max(ipv6_len - 8, 0)
                else:
                    payload = 0

            proto = "UDP"

        elif proto_num in (1, 58):
            sport = dport = 0
            flags = 0

            ip_len = _int(f[15], -1)
            ip_hdr = _int(f[16], -1)
            ipv6_len = _int(f[17], -1)

            if ip_len > 0 and ip_hdr >= 0:
                payload = max(ip_len - ip_hdr - 8, 0)
            elif ipv6_len >= 0:
                payload = max(ipv6_len - 8, 0)
            else:
                payload = 0

            proto = "ICMP"

        else:
            self.other_proto += 1
            return None

        self.parsed += 1

        return Packet(
            ts=ts,
            length=length,
            src_ip=src,
            dst_ip=dst,
            src_port=sport,
            dst_port=dport,
            proto=proto,
            flags=flags,
            payload=payload,
        )