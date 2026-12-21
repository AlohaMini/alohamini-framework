"""Configure a dedicated NetworkManager profile for a direct Ethernet link."""

import ipaddress
import json
import os
import shutil
import subprocess
import sys
import uuid

DEFAULT_SUBNET = ipaddress.IPv4Network("192.168.40.0/24")
ROLE_OFFSETS = {"pc": 6, "pi": 4}


def _run(*command, privileged=False):
    if privileged and os.geteuid() != 0:
        command = ("sudo", "--", *command)
    result = subprocess.run(
        command, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(detail or f"{command[0]} exited with status {result.returncode}")
    return result.stdout


def _carrier(interface):
    value = _run("nmcli", "-g", "WIRED-PROPERTIES.CARRIER", "device", "show", interface)
    return value.strip() == "on"


def _ethernet_interface(requested):
    devices = _run("nmcli", "-t", "-e", "no", "-f", "DEVICE,TYPE,STATE", "device", "status")
    interfaces = [
        name
        for name, kind, state in (row.split(":", 2) for row in devices.splitlines())
        if kind == "ethernet" and state != "unmanaged"
    ]
    if not interfaces:
        raise RuntimeError("NetworkManager 未管理任何有线网卡。")
    if requested is not None:
        if requested not in interfaces:
            raise ValueError(f"{requested} 不在可配置的有线网卡中：{', '.join(interfaces)}")
        return requested
    if len(interfaces) == 1:
        return interfaces[0]
    connected = [name for name in interfaces if _carrier(name)]
    if len(connected) != 1:
        raise ValueError(f"请用 --interface 选择有线网卡：{', '.join(interfaces)}")
    return connected[0]


def _ipv4_addresses():
    return {
        device["ifname"]: [
            ipaddress.IPv4Interface(f"{info['local']}/{info['prefixlen']}")
            for info in device.get("addr_info", [])
            if info["family"] == "inet"
        ]
        for device in json.loads(_run("ip", "-j", "-4", "address", "show"))
    }


def _profile_uuid(name, marker):
    profiles = _run("nmcli", "-t", "-e", "no", "-f", "UUID,NAME", "connection", "show")
    rows = [row.split(":", 1) for row in profiles.splitlines()]
    # Older releases assigned the deterministic marker directly as the UUID.
    matches = [uid for uid, label in rows if uid == marker or label == name]
    if len(matches) > 1:
        raise RuntimeError(f"有多个连接匹配 {name}，请先检查 NetworkManager 配置。")
    if not matches:
        return None
    uid = matches[0]
    if uid != marker:
        stable = _run("nmcli", "-g", "connection.stable-id", "connection", "show", "uuid", uid)
        if stable.strip() != marker:
            raise RuntimeError(f"已有同名连接 {name}，请先重命名该连接。")
    return uid


def _apply_profile(interface, address, active_addresses):
    name = f"alohamini-wired-{interface}"
    marker = str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"https://github.com/AlohaMini/alohamini-framework/{name}")
    )
    settings = {
        "connection.autoconnect-priority": "999",
        "ipv4.method": "manual",
        "ipv4.addresses": str(address),
        "ipv4.gateway": "",
        "ipv4.dns": "",
        "ipv4.routes": "",
        "ipv4.never-default": "yes",
        "ipv6.method": "disabled",
    }
    properties = [value for pair in settings.items() for value in pair]
    profile_id = _profile_uuid(name, marker)
    autoconnect = "no"
    needs_activation = True
    if profile_id is None:
        _run(
            "nmcli",
            "connection",
            "add",
            "type",
            "ethernet",
            "ifname",
            interface,
            "con-name",
            name,
            "connection.stable-id",
            marker,
            "connection.autoconnect",
            "no",
            *properties,
            privileged=True,
        )
        profile_id = _profile_uuid(name, marker)
        if profile_id is None:
            raise RuntimeError(f"未找到刚创建的有线连接 {name}。")
    else:
        fields = (
            "connection.type",
            "connection.interface-name",
            "connection.autoconnect",
            *settings,
        )
        connection_type, bound_interface, autoconnect, *values = _run(
            "nmcli",
            "-g",
            ",".join(fields),
            "connection",
            "show",
            "uuid",
            profile_id,
        ).splitlines()
        if (connection_type, bound_interface) != ("802-3-ethernet", interface):
            raise RuntimeError(f"已有配置 {profile_id} 与网卡 {interface} 不匹配。")
        if values != list(settings.values()):
            _run("nmcli", "connection", "modify", "uuid", profile_id, *properties, privileged=True)
        else:
            active = _run("nmcli", "-t", "-f", "UUID,DEVICE", "connection", "show", "--active")
            needs_activation = (
                f"{profile_id}:{interface}" not in active.splitlines()
                or address not in active_addresses
            )
    if needs_activation:
        _run(
            "nmcli",
            "--wait",
            "15",
            "connection",
            "up",
            "uuid",
            profile_id,
            "ifname",
            interface,
            privileged=True,
        )
    if autoconnect != "yes":
        _run(
            "nmcli",
            "connection",
            "modify",
            "uuid",
            profile_id,
            "connection.autoconnect",
            "yes",
            privileged=True,
        )
    return name


def configure_wired(*, role, interface, subnet, dry_run):
    if sys.platform != "linux" or not shutil.which("nmcli") or not shutil.which("ip"):
        raise RuntimeError("有线直连配置需要 Linux、NetworkManager（nmcli）和 iproute2（ip）。")
    if subnet.num_addresses < 8 or subnet.is_loopback or subnet.is_multicast:
        raise ValueError(f"请选择能容纳直连地址的 IPv4 单播网段，例如 {DEFAULT_SUBNET}。")
    address = ipaddress.IPv4Interface((subnet[ROLE_OFFSETS[role]], subnet.prefixlen))
    peer = subnet[ROLE_OFFSETS["pi" if role == "pc" else "pc"]]
    interface = _ethernet_interface(interface)
    addresses = _ipv4_addresses()
    for other, assigned in addresses.items():
        if other != interface and any(subnet.overlaps(item.network) for item in assigned):
            raise ValueError(
                f"网段 {subnet} 与 {other} 的 IPv4 网段重叠。请在两端指定相同的空闲 --subnet。"
            )

    print(f"网口 {interface} · 本机 {address} · 对端 {peer}", flush=True)
    if dry_run:
        return
    if not _carrier(interface):
        raise RuntimeError(f"{interface} 无网线链路。请插好网线后重试。")
    name = _apply_profile(interface, address, addresses.get(interface, []))
    print(f"有线连接已启用（{name}）。")
    print(f"{'--host' if role == 'pc' else 'Host 地址'} {subnet[ROLE_OFFSETS['pi']]}")
