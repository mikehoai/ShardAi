"""Lightweight LAN mDNS / Multicast Room Discovery for ShardAi Nodes.

Allows nodes on the same local subnet to advertise and discover active rooms
without requiring internet access to the central Cloudflare Signaling Server.
"""

import asyncio
from dataclasses import dataclass
import json
import logging
import socket
import struct
import time
from typing import Any

logger = logging.getLogger("shardai.p2p.mdns")

MDNS_MULTICAST_GROUP: str = "224.0.0.251"
SHARDAI_MDNS_PORT: int = 5353
FALLBACK_LAN_PORT: int = 49535
PROBE_MAGIC: bytes = b"SHARDAI_MDNS_DISCOVER_V1"
MAX_MDNS_SCAN_PACKETS: int = 256
VALID_BEACON_MODALITIES: frozenset[str] = frozenset({"text", "vision", "audio", "multimodal"})


def normalize_beacon_modality(value: Any) -> str | None:
    """Normalize an optional beacon modality value, returning `None` if absent or invalid."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if cleaned in VALID_BEACON_MODALITIES else None


@dataclass(frozen=True, slots=True)
class LanRoomBeacon:
    """Room metadata advertised over LAN mDNS multicast (never includes secret keys)."""

    node_id: str
    room_id: str
    model: str
    ram_gb: float
    is_private: bool
    is_unlisted: bool
    p2p_port: int
    shard_layer_start: int = 0
    shard_layer_end: int = 15
    total_layers: int = 32
    role: str = "primary"
    modality: str | None = None
    announced_to_cloud: bool = False


class _MdnsResponderProtocol(asyncio.DatagramProtocol):
    """UDP multicast responder replying to ShardAi LAN room discovery probes."""

    def __init__(self, beacon: LanRoomBeacon) -> None:
        self.beacon: LanRoomBeacon = beacon
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if data != PROBE_MAGIC or self.beacon.is_unlisted or self.transport is None:
            return
        payload: dict[str, Any] = {
            "type": "SHARDAI_MDNS_ROOM_V1",
            "node_id": self.beacon.node_id,
            "room_id": self.beacon.room_id,
            "model": self.beacon.model,
            "ram_gb": self.beacon.ram_gb,
            "is_private": self.beacon.is_private,
            "p2p_port": self.beacon.p2p_port,
            "shard_layer_start": self.beacon.shard_layer_start,
            "shard_layer_end": self.beacon.shard_layer_end,
            "total_layers": self.beacon.total_layers,
            "role": self.beacon.role,
            "announced_to_cloud": self.beacon.announced_to_cloud,
        }
        normalized_modality = normalize_beacon_modality(self.beacon.modality)
        if normalized_modality is not None:
            payload["modality"] = normalized_modality
        reply_payload = json.dumps(payload).encode("utf-8")
        try:
            self.transport.sendto(reply_payload, addr)
        except Exception:
            pass


def _list_local_ipv4_addresses() -> list[str]:
    """Return unique non-loopback local IPv4 addresses for multi-NIC LAN multicast/broadcast."""
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                addresses.add(ip)
    except OSError:
        pass

    # Ubuntu /etc/hosts often maps hostname to 127.0.1.1; probe RFC1918 subnets as fallback.
    for target in ("10.255.255.255", "192.168.255.255", "172.16.255.255"):
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((target, 1))
            ip = str(probe.getsockname()[0])
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                addresses.add(ip)
        except OSError:
            pass
        finally:
            probe.close()

    return sorted(addresses)


class LanMdnsService:
    """Manages local mDNS advertisement and non-blocking LAN room scanning."""

    def __init__(self) -> None:
        self._transport: asyncio.DatagramTransport | None = None
        self._active_beacon: LanRoomBeacon | None = None

    async def start_advertising(self, beacon: LanRoomBeacon) -> None:
        """Start responding to LAN mDNS room probes if the room is not unlisted."""
        await self.stop_advertising()
        self._active_beacon = beacon
        if beacon.is_unlisted:
            return

        loop = asyncio.get_running_loop()
        for port in (FALLBACK_LAN_PORT, SHARDAI_MDNS_PORT):
            sock: socket.socket | None = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if hasattr(socket, "SO_REUSEPORT"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                sock.bind(("", port))
                for iface_ip in ["0.0.0.0", *_list_local_ipv4_addresses()]:
                    try:
                        mreq = struct.pack(
                            "4s4s",
                            socket.inet_aton(MDNS_MULTICAST_GROUP),
                            socket.inet_aton(iface_ip),
                        )
                        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                    except OSError as exc:
                        logger.debug(
                            "Could not join multicast group on port %d (%s): %s",
                            port,
                            iface_ip,
                            exc,
                        )
                sock.setblocking(False)

                transport, _ = await loop.create_datagram_endpoint(
                    lambda: _MdnsResponderProtocol(beacon),
                    sock=sock,
                )
                self._transport = transport  # type: ignore[assignment]
                logger.info(
                    "LAN mDNS room advertiser active on %s:%d (room=%s)",
                    MDNS_MULTICAST_GROUP,
                    port,
                    beacon.room_id,
                )
                return
            except OSError as exc:
                if sock is not None:
                    sock.close()
                logger.debug("Could not bind mDNS port %d: %s", port, exc)

    async def stop_advertising(self) -> None:
        """Stop advertising LAN rooms and release UDP multicast socket."""
        self._active_beacon = None
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception as exc:
                logger.debug("Ignoring mDNS transport close error: %s", exc)
            finally:
                self._transport = None

    async def scan_lan_rooms(self, timeout_seconds: float = 0.25) -> list[dict[str, Any]]:
        """Send an mDNS multicast probe and collect active LAN room beacons within timeout."""
        discovered: dict[str, dict[str, Any]] = {}

        # Include local active beacon if advertising on this host
        if self._active_beacon is not None and not self._active_beacon.is_unlisted:
            discovered[f"{self._active_beacon.room_id}:{self._active_beacon.node_id}"] = {
                "node_id": self._active_beacon.node_id,
                "room_id": self._active_beacon.room_id,
                "model": self._active_beacon.model,
                "ram_gb": self._active_beacon.ram_gb,
                "is_private": self._active_beacon.is_private,
                "p2p_port": self._active_beacon.p2p_port,
                "shard_layer_start": self._active_beacon.shard_layer_start,
                "shard_layer_end": self._active_beacon.shard_layer_end,
                "total_layers": self._active_beacon.total_layers,
                "role": self._active_beacon.role,
                "modality": normalize_beacon_modality(self._active_beacon.modality),
                "announced_to_cloud": self._active_beacon.announced_to_cloud,
                "ip_address": "127.0.0.1",
            }

        def _probe_interface(bind_ip: str | None) -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            try:
                sock.settimeout(timeout_seconds)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
                targets: list[str] = [MDNS_MULTICAST_GROUP, "255.255.255.255"]
                if bind_ip is not None:
                    sock.bind((bind_ip, 0))
                    sock.setsockopt(
                        socket.IPPROTO_IP,
                        socket.IP_MULTICAST_IF,
                        socket.inet_aton(bind_ip),
                    )
                    octets = bind_ip.split(".")
                    if len(octets) == 4:
                        targets.append(f"{octets[0]}.{octets[1]}.{octets[2]}.255")
                else:
                    targets.append("127.0.0.1")

                for target_port in (FALLBACK_LAN_PORT, SHARDAI_MDNS_PORT):
                    for target_host in targets:
                        try:
                            sock.sendto(PROBE_MAGIC, (target_host, target_port))
                        except OSError:
                            pass

                deadline = time.monotonic() + max(0.0, timeout_seconds) + 0.1
                packets_seen = 0
                while packets_seen < MAX_MDNS_SCAN_PACKETS:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if timeout_seconds > 0:
                        sock.settimeout(min(timeout_seconds, remaining))
                    try:
                        packet, addr = sock.recvfrom(4096)
                    except (TimeoutError, socket.timeout, OSError):
                        break
                    packets_seen += 1
                    try:
                        data = json.loads(packet.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                        continue
                    if isinstance(data, dict) and data.get("type") == "SHARDAI_MDNS_ROOM_V1":
                        data.setdefault("ip_address", addr[0])
                        if "modality" in data:
                            data["modality"] = normalize_beacon_modality(data.get("modality"))
                        found.append(data)
            except OSError:
                pass
            finally:
                sock.close()
            return found

        def _blocking_probe() -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            bind_ips: list[str | None] = [None, *_list_local_ipv4_addresses()]
            for bip in bind_ips:
                found.extend(_probe_interface(bip))
            return found

        try:
            probed_items = await asyncio.to_thread(_blocking_probe)
            for item in probed_items:
                key = f"{item.get('room_id')}:{item.get('node_id')}"
                discovered[key] = item
        except Exception as exc:
            logger.debug("LAN mDNS scan skipped/failed: %s", exc)

        return list(discovered.values())


lan_mdns_service = LanMdnsService()
