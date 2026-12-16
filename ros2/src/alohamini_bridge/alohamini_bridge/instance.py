"""Local, cooperative handover of an idle hardware Bridge."""

import errno
import hashlib
import json
import os
import socket
import struct
import time

import rclpy
from rclpy.executors import ExternalShutdownException


class BridgeConflictError(RuntimeError):
    pass


class BridgeReplaced(Exception):
    """Return from the executor and run the usual node/launch shutdown."""


def _peer(socket_peer):
    credentials = socket_peer.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    pid, uid, _ = struct.unpack("3i", credentials)
    return pid, uid


def _request_release(address, target, topic, domain):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
        peer.settimeout(2)
        try:
            peer.connect(address)
            pid, uid = _peer(peer)
            if uid != os.getuid():
                raise BridgeConflictError(f"Bridge PID {pid} belongs to another user")
            peer.sendall(json.dumps(target).encode())
            reply = peer.recv(1024)
        except OSError as exc:
            raise BridgeConflictError(
                f"A local AlohaMini Bridge already owns {topic} in ROS domain {domain}; "
                "it did not confirm handover"
            ) from exc
    if reply != b"releasing":
        reason = reply.decode(errors="replace") or "no handover confirmation"
        raise BridgeConflictError(f"Bridge PID {pid} keeps {topic}: {reason}")
    return pid


def claim_joint_state_topic(node, topic, listener, target):
    topic = node.resolve_topic_name(topic)
    domain = node.context.get_domain_id()
    key = hashlib.sha256(f"{domain}:{topic}".encode()).hexdigest()
    address = f"\0alohamini-bridge-{key}"
    replaced = False
    try:
        listener.bind(address)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        pid = _request_release(address, target, topic, domain)
        node.get_logger().info(f"Waiting for idle Bridge PID {pid} to release {topic}")
        deadline = time.monotonic() + 12
        while True:
            try:
                listener.bind(address)
                break
            except OSError as retry:
                if retry.errno != errno.EADDRINUSE:
                    raise
                if time.monotonic() >= deadline:
                    raise BridgeConflictError(
                        f"Timed out waiting for {topic} to be released"
                    ) from retry
                time.sleep(0.05)
        replaced = True

    deadline = time.monotonic() + 1.0
    while rclpy.ok(context=node.context):
        peer = next(
            (
                info
                for info in node.get_publishers_info_by_topic(topic)
                if info.node_name
                in {node.get_name(), "alohamini_bridge", "alohamini_lerobot_bridge"}
            ),
            None,
        )
        expired = time.monotonic() >= deadline
        if peer and (not replaced or expired):
            name = f"{peer.node_namespace.rstrip('/')}/{peer.node_name}"
            gid = bytes(peer.endpoint_gid).hex(":")
            raise BridgeConflictError(
                f"Bridge {name} already publishes {topic} in ROS domain {domain} (GID {gid})"
            )
        if expired:
            listener.listen(1)
            listener.setblocking(False)
            return
        time.sleep(0.05)
    raise ExternalShutdownException()


def poll_replacement(node, listener, target):
    try:
        peer, _ = listener.accept()
    except BlockingIOError:
        return
    with peer:
        peer.settimeout(0.1)
        pid, uid = _peer(peer)
        if uid != os.getuid():
            return
        try:
            requested = json.loads(peer.recv(1024))
            enabled, pending, _ = node.commands.status()
            if requested != list(target):
                reply = f"different Host or robot configuration (current Host {target[0]})".encode()
            elif enabled or pending:
                reply = b"commands enabled or stop pending"
            else:
                reply = b"releasing"
            peer.sendall(reply)
        except (OSError, ValueError):
            return
    if reply == b"releasing":
        node.get_logger().info(f"Idle Bridge yielding to local PID {pid} for Host {target[0]}")
        raise BridgeReplaced()
