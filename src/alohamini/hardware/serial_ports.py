"""Cross-platform USB serial enumeration preserving driver-openable device names."""

import sys
from pathlib import Path


def serial_port_key(device):
    # Windows COM ports are device names; resolving them as paths breaks serial drivers.
    return device.upper() if sys.platform == "win32" else str(Path(device).resolve())


def usb_ports():
    from serial.tools import list_ports

    return {
        serial_port_key(port.device): port
        for port in list_ports.comports(include_links=False)
        if port.vid is not None and port.pid is not None
    }
