"""Lightweight LAN mDNS / Multicast Room Discovery for ShardAi Nodes.

Allows nodes on the same local subnet to advertise and discover active rooms
without requiring internet access to the central Cloudflare Signaling Server.
"""

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import struct
import time
from types import MappingProxyType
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


def _parse_strict_beacon_int(value: Any) -> int | None:
    """Parse an integer beacon field strictly, rejecting booleans and non-integral values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            return int(cleaned, 10)
        except ValueError:
            return None
    return None


def normalize_canonical_ip(value: Any) -> str | None:
    """Normalize an IPv4/IPv6 literal canonically, stripping any `%zone` suffix."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.startswith("[") or cleaned.endswith("]"):
        if not (cleaned.startswith("[") and cleaned.endswith("]")):
            return None
        inner = cleaned[1:-1].strip()
        if not inner:
            return None
        ip_base, sep, zone = inner.partition("%")
        if sep and not zone:
            return None
        try:
            addr = ipaddress.ip_address(ip_base)
        except ValueError:
            return None
        if addr.version != 6:
            return None
    else:
        ip_base, sep, zone = cleaned.partition("%")
        if sep and not zone:
            return None
        try:
            addr = ipaddress.ip_address(ip_base)
        except ValueError:
            return None
        if sep and addr.version != 6:
            return None

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(addr)


def compute_lan_beacon_auth_token(
    room_key_hash: str,
    *,
    room_id: str,
    node_id: str,
    model: str,
    p2p_port: int,
    shard_layer_start: int,
    shard_layer_end: int,
    ip_address: str,
    seed_port: int | None = None,
) -> str:
    """Compute an HMAC-SHA256 authentication tag for a private-room LAN beacon."""
    if not isinstance(room_key_hash, str) or not room_key_hash.strip():
        raise ValueError("room_key_hash must be a non-empty string")
    if isinstance(seed_port, bool):
        raise ValueError("seed_port must be an integer or None")
    canonical_ip = normalize_canonical_ip(ip_address)
    if canonical_ip is None:
        raise ValueError("ip_address must be a valid IPv4 or IPv6 address")
    normalized_seed_port: int | None = int(seed_port) if seed_port is not None else None
    normalized_key = room_key_hash.strip().encode("utf-8")
    canonical_payload = json.dumps(
        [
            "SHARDAI_LAN_BEACON_AUTH_V1",
            room_id,
            node_id,
            model,
            int(p2p_port),
            int(shard_layer_start),
            int(shard_layer_end),
            canonical_ip,
            normalized_seed_port,
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hmac.new(normalized_key, canonical_payload, hashlib.sha256).hexdigest()


def verify_lan_beacon_auth_token(beacon: dict[str, Any], room_key_hash: str) -> bool:
    """Verify a LAN beacon's HMAC-SHA256 `room_auth_token` against `room_key_hash`."""
    if not isinstance(beacon, Mapping):
        return False
    if not isinstance(room_key_hash, str) or not room_key_hash.strip():
        return False
    token = beacon.get("room_auth_token")
    if not isinstance(token, str) or not token.strip():
        return False
    room_id = beacon.get("room_id")
    node_id = beacon.get("node_id")
    model = beacon.get("model")
    canonical_ip = normalize_canonical_ip(beacon.get("ip_address"))
    if (
        not isinstance(room_id, str)
        or not room_id.strip()
        or not isinstance(node_id, str)
        or not node_id.strip()
        or not isinstance(model, str)
        or canonical_ip is None
    ):
        return False
    p2p_port = _parse_strict_beacon_int(beacon.get("p2p_port"))
    shard_layer_start = _parse_strict_beacon_int(beacon.get("shard_layer_start"))
    shard_layer_end = _parse_strict_beacon_int(beacon.get("shard_layer_end"))
    if p2p_port is None or shard_layer_start is None or shard_layer_end is None:
        return False
    seed_port: int | None = None
    if "seed_port" in beacon and beacon.get("seed_port") is not None:
        seed_port = _parse_strict_beacon_int(beacon.get("seed_port"))
        if seed_port is None:
            return False
    expected = compute_lan_beacon_auth_token(
        room_key_hash,
        room_id=room_id,
        node_id=node_id,
        model=model,
        p2p_port=p2p_port,
        shard_layer_start=shard_layer_start,
        shard_layer_end=shard_layer_end,
        ip_address=canonical_ip,
        seed_port=seed_port,
    )
    return hmac.compare_digest(token.strip(), expected)


def build_lan_beacon_auth_tokens_by_ip(
    room_key_hash: str,
    *,
    room_id: str,
    node_id: str,
    model: str,
    p2p_port: int,
    shard_layer_start: int,
    shard_layer_end: int,
    ip_addresses: Iterable[str] | None = None,
    seed_port: int | None = None,
) -> Mapping[str, str]:
    """Build an immutable mapping of canonical local IP -> HMAC `room_auth_token`."""
    candidates = (
        list(ip_addresses)
        if ip_addresses is not None
        else ["127.0.0.1", *_list_local_ipv4_addresses()]
    )
    tokens: dict[str, str] = {}
    for raw_ip in candidates:
        canonical_ip = normalize_canonical_ip(raw_ip)
        if canonical_ip is None or canonical_ip in tokens:
            continue
        tokens[canonical_ip] = compute_lan_beacon_auth_token(
            room_key_hash,
            room_id=room_id,
            node_id=node_id,
            model=model,
            p2p_port=p2p_port,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
            ip_address=canonical_ip,
            seed_port=seed_port,
        )
    return MappingProxyType(tokens)


def select_lan_beacon_auth_token_for_ip(
    beacon: "LanRoomBeacon",
    local_ip: str | None,
) -> str | None:
    """Return the IP-bound `room_auth_token` for `local_ip`, falling back to `beacon.room_auth_token`."""
    if beacon.room_auth_tokens_by_ip and local_ip:
        canonical_ip = normalize_canonical_ip(local_ip)
        if canonical_ip is not None:
            matched = beacon.room_auth_tokens_by_ip.get(canonical_ip)
            if matched:
                return matched
        raw_matched = beacon.room_auth_tokens_by_ip.get(local_ip)
        if raw_matched:
            return raw_matched
    return beacon.room_auth_token


def _resolve_local_ipv4_for_peer(peer_ip: str, peer_port: int) -> str | None:
    """Resolve the local IPv4 interface address that routes to `peer_ip`."""
    canonical_peer = normalize_canonical_ip(peer_ip)
    if canonical_peer is None:
        return None
    if canonical_peer.startswith("127.") or canonical_peer == "::1":
        return "127.0.0.1"
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((canonical_peer, max(1, int(peer_port))))
        local_ip = normalize_canonical_ip(str(probe.getsockname()[0]))
        if local_ip is not None and local_ip != "0.0.0.0":
            return local_ip
    except OSError:
        pass
    finally:
        probe.close()
    return None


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
    seed_port: int | None = None
    room_auth_token: str | None = None
    room_auth_tokens_by_ip: Mapping[str, str] | None = None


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
        if self.beacon.seed_port is not None:
            payload["seed_port"] = int(self.beacon.seed_port)
        normalized_modality = normalize_beacon_modality(self.beacon.modality)
        if normalized_modality is not None:
            payload["modality"] = normalized_modality
        local_ip = _resolve_local_ipv4_for_peer(addr[0], addr[1])
        auth_token = select_lan_beacon_auth_token_for_ip(self.beacon, local_ip)
        if auth_token:
            payload["room_auth_token"] = auth_token
        reply_payload = json.dumps(payload).encode("utf-8")
        try:
            self.transport.sendto(reply_payload, addr)
        except Exception:
            pass


_CGNAT_V4_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_RFC1918_172_V4_NETWORK = ipaddress.IPv4Network("172.16.0.0/12")


def _detect_default_route_ipv4() -> str | None:
    """Query OS routing table for the primary outbound IPv4 address (no packet sent)."""
    for target in ("8.8.8.8", "1.1.1.1"):
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((target, 80))
            local_ip = normalize_canonical_ip(str(probe.getsockname()[0]))
            if (
                local_ip is not None
                and local_ip != "0.0.0.0"
                and not local_ip.startswith("127.")
                and not local_ip.startswith("169.254.")
            ):
                return local_ip
        except OSError:
            pass
        finally:
            probe.close()
    return None


def _ipv4_lan_priority(
    ip: str,
    default_route_ip: str | None = None,
) -> tuple[int, str]:
    """Rank local IPv4 addresses so physical LAN/default-route NICs beat virtual adapters."""
    if default_route_ip is not None and ip == default_route_ip:
        return (0, ip)
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        return (4, ip)
    if ip.startswith("192.168.56.") or addr in _RFC1918_172_V4_NETWORK:
        # VirtualBox host-only (`192.168.56.x`), Docker, WSL2, and Hyper-V virtual switches.
        return (2, ip)
    if ip.startswith("192.168.") or ip.startswith("10."):
        return (1, ip)
    if addr in _CGNAT_V4_NETWORK or addr.is_private:
        return (3, ip)
    return (3, ip)


def _list_local_ipv4_addresses() -> list[str]:
    """Return unique non-loopback local IPv4 addresses sorted by physical LAN priority."""
    addresses: set[str] = set()
    default_ip = _detect_default_route_ipv4()
    if default_ip is not None:
        addresses.add(default_ip)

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

    return sorted(addresses, key=lambda ip: _ipv4_lan_priority(ip, default_ip))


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
            local_beacon_entry: dict[str, Any] = {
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
            if self._active_beacon.seed_port is not None:
                local_beacon_entry["seed_port"] = int(self._active_beacon.seed_port)
            self_auth_token = select_lan_beacon_auth_token_for_ip(
                self._active_beacon, "127.0.0.1"
            )
            if self_auth_token:
                local_beacon_entry["room_auth_token"] = self_auth_token
            discovered[f"{self._active_beacon.room_id}:{self._active_beacon.node_id}"] = (
                local_beacon_entry
            )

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
                        data["ip_address"] = addr[0]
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
