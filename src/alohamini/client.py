# SPDX-License-Identifier: Apache-2.0
"""Client for the deployed AlohaMini Host, independent of LeRobot and ROS."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from uuid import uuid4

from alohamini.errors import (
    CommandRejectedError,
    ConnectionError,
    ProtocolError,
    ResponseTimeoutError,
)
from alohamini.protocol import (
    CONTROL_PROTOCOL_VERSION,
    IDLE_LEASE,
    MAX_FRAME_BYTES,
    MAX_MESSAGE_BYTES,
    MAX_MESSAGE_FRAMES,
    HostSnapshot,
    command_target_keys,
    decode_command_context,
    decode_reply,
    encode_command,
    encode_request,
    supports_control_protocol,
)
from alohamini.schema import CommandIdentity
from alohamini.software_version import software_identity

logger = logging.getLogger(__name__)
_SOFTWARE_LABELS = ("package_version", "git_revision", "git_branch")


def _software_v1(identity):
    return (
        isinstance(identity, Mapping)
        and type(identity.get("schema_version")) is int
        and identity["schema_version"] == 1
    )


def _source_digest(identity, field="source_sha256"):
    if not _software_v1(identity):
        return None
    value = identity.get(field)
    if isinstance(value, str) and len(value) == 64:
        value = value.lower()
        if all(char in "0123456789abcdef" for char in value):
            return value
    return None


def _software_label(identity):
    if not isinstance(identity, Mapping):
        return "unavailable"

    def label(key, limit):
        value = identity.get(key)
        return (
            value[:limit].replace("\n", " ").replace("\r", " ")
            if isinstance(value, str)
            else "unknown"
        )

    return (
        f"{label('package_version', 40)} "
        f"(git {label('git_revision', 12)}, source {(_source_digest(identity) or 'unknown')[:12]})"
    )


def control_feedback_valid(snapshot: HostSnapshot | None) -> bool:
    """Bound blind control by the Host watchdog, independently of dataset timing."""
    if snapshot is None:
        return False
    safety = snapshot.payload.get("_safety")
    if not safety:
        return False
    timeout = safety.get("command_watchdog_timeout_s", 1.0)
    return time.monotonic() - snapshot.request_started_s < timeout


def control_session_compatible(
    previous: HostSnapshot | None, snapshot: HostSnapshot, client_id: str
) -> bool:
    """Allow an available lease on the same calibrated Host after a watchdog stop."""
    if previous is None:
        return False
    before, after = previous.payload.get("_safety"), snapshot.payload.get("_safety")
    if not before or not after:
        return False
    return (
        before.get("control_owner") in (None, client_id)
        and before.get("host_session_id") == after.get("host_session_id")
        and after.get("control_owner") in (None, client_id)
        and after.get("phase") in ("ready", "active")
        and snapshot.payload["_robot_metadata"] == previous.payload["_robot_metadata"]
        and snapshot.payload.get("lift_axis.reference_sequence")
        == previous.payload.get("lift_axis.reference_sequence")
    )


def format_missing_cameras(snapshot: HostSnapshot, missing: Iterable[str]) -> str:
    """Format missing camera names with structured Host state/details when available."""
    status = snapshot.payload.get("_camera_status")
    states = status.get("states") if isinstance(status, Mapping) else None
    details = status.get("details") if isinstance(status, Mapping) else None
    if not isinstance(states, Mapping):
        states = {}
    if not isinstance(details, Mapping):
        details = {}
    parts = []
    for name in missing:
        state = states.get(name)
        detail = details.get(name)
        if isinstance(state, str) and state and state != "ready":
            if isinstance(detail, str) and detail:
                parts.append(f"{name} ({state}: {detail})")
            else:
                parts.append(f"{name} ({state})")
        else:
            parts.append(name)
    return ", ".join(parts)


class CameraReadiness:
    """Check startup frames one snapshot at a time without blocking a control loop."""

    def __init__(self, cameras: Iterable[str], *, fps: float) -> None:
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        # Allow a second request even for low-rate policies.
        self.retry_period_s = min(1 / fps, 0.1)
        if isinstance(cameras, str):
            raise ValueError("Pass a collection of camera names")
        self.cameras = tuple(cameras)
        if any(not isinstance(name, str) or not name for name in self.cameras):
            raise ValueError("Camera names must be nonempty strings")
        self._since: float | None = None

    def pending(self, snapshot: HostSnapshot) -> list[str]:
        """Return missing or pre-start cameras. Never combine frames across replies."""
        if not self.cameras:
            return []
        enabled = snapshot.payload["_robot_metadata"].get("cameras", ())
        disabled = sorted(set(self.cameras) - set(enabled))
        if disabled:
            raise ValueError("Host has not enabled cameras: " + ", ".join(disabled))
        status = snapshot.payload.get("_camera_status", {})
        if status.get("error"):
            raise RuntimeError(f"Host camera response failed: {status['error']}")
        errors = status.get("errors", {})
        timing = snapshot.payload.get("_host_timing", {})
        # Compare Host times only. A cached JPEG may predate the encoder wake-up.
        if self._since is None:
            self._since = timing.get("state_sample_started_monotonic_s")
        stamps = timing.get("camera_capture_monotonic_s", {})
        waiting = []
        for name in self.cameras:
            if name in errors:
                raise RuntimeError(f"Host camera {name} failed: {errors[name]}")
            if name not in snapshot.images or (
                self._since is not None and stamps.get(name, -1) < self._since
            ):
                waiting.append(name)
        return waiting


def wait_for_cameras(
    client: HostClient,
    cameras: Iterable[str],
    *,
    timeout_s: float = 1.0,
    fps: float = 30,
    validate=None,
    retry_timeouts: bool = False,
    clock=time.monotonic,
    sleep=time.sleep,
) -> HostSnapshot:
    """Return one complete realtime snapshot, validating every reply before use.

    Incomplete camera replies are retried up to timeout_s. When retry_timeouts
    is True, transient ResponseTimeoutError polls keep the in-flight image
    request alive via client.read() until timeout_s expires; other transport
    and validation errors propagate immediately. Use CameraReadiness directly
    inside active control loops.
    """
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 60:
        raise ValueError("timeout_s must be in (0, 60]")
    readiness = CameraReadiness(cameras, fps=fps)
    waiting = list(readiness.cameras)
    deadline = clock() + timeout_s
    timed_out = False
    last_timeout: ResponseTimeoutError | None = None
    last_snapshot: HostSnapshot | None = None
    while (remaining := deadline - clock()) > 0:
        attempt_started = clock()
        try:
            if timed_out and hasattr(client, "read"):
                per_poll = getattr(client, "_timeout_s", None)
                poll_timeout = (
                    min(remaining, per_poll)
                    if isinstance(per_poll, (int, float))
                    and not isinstance(per_poll, bool)
                    and per_poll > 0
                    else remaining
                )
                snapshot = client.read(include_images=True, timeout_s=poll_timeout)
            else:
                snapshot = client.refresh(include_images=True, timeout_s=remaining)
        except ResponseTimeoutError as exc:
            if not retry_timeouts:
                raise
            timed_out = True
            last_timeout = exc
            if clock() <= attempt_started:
                pause = min(readiness.retry_period_s, max(0.0, deadline - clock()))
                if pause > 0:
                    sleep(pause)
            continue
        timed_out = False
        last_timeout = None
        if validate is not None:
            validate(snapshot)
        last_snapshot = snapshot
        waiting = readiness.pending(snapshot)
        now = clock()
        if not waiting and now < deadline:
            return snapshot
        next_read = snapshot.request_started_s + readiness.retry_period_s
        if max(now, next_read) >= deadline:
            break
        if next_read > now:
            sleep(next_read - now)
    if last_timeout is not None:
        raise last_timeout
    names = waiting or readiness.cameras
    missing = (
        format_missing_cameras(last_snapshot, names)
        if last_snapshot is not None
        else ", ".join(names)
    )
    raise RuntimeError(f"Timed out waiting for camera frames: {missing}")


class HostClient:
    """Single-threaded client with a bounded observation request window.

    Use a context manager or call close(). Ordinary read timeouts retain pending
    requests until their lifetime expires. Brief response gaps retain control
    context; prolonged feedback loss prevents new commands.
    Reading never opens a command socket. Commands use deployed Host units, not
    implicit SI conversions. Closing drops queued messages; the Host watchdog,
    not this method, is responsible for stopping a disconnected controller.
    Teleoperation opts into prefetch_before_decode; other workflows retain
    explicit prefetch so their sampling/refresh boundaries do not change.
    """

    def __init__(
        self,
        host: str,
        *,
        port: int = 5556,
        command_port: int = 5555,
        expected_model: str | None = None,
        timeout_s: float = 1.0,
        request_window: int = 3,
        prefetch_before_decode: bool = False,
    ) -> None:
        if not isinstance(host, str) or not host or any(c.isspace() or c in "/:[]" for c in host):
            raise ValueError("host must be an IPv4 address or hostname")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if type(command_port) is not int or not 1 <= command_port <= 65535:
            raise ValueError("command_port must be an integer in [1, 65535]")
        if type(request_window) is not int or not 1 <= request_window <= 16:
            raise ValueError("request_window must be an integer in [1, 16]")
        if type(prefetch_before_decode) is not bool:
            raise ValueError("prefetch_before_decode must be a bool")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 60
        ):
            raise ValueError("timeout_s must be finite and in (0, 60]")
        if expected_model is not None and (
            not isinstance(expected_model, str) or not expected_model
        ):
            raise ValueError("expected_model must be a nonempty string or None")
        self._endpoint = f"tcp://{host}:{port}"
        self._command_endpoint = f"tcp://{host}:{command_port}"
        self._expected_model = expected_model
        # Capture once before the first request deadline; no filesystem or Git
        # work belongs in the observation/control loop.
        self._software = software_identity()
        self._local_digest = _source_digest(self._software)
        self._local_control = _source_digest(self._software, "control_sha256")
        self._host_software: dict | None = None
        self._software_warning_key = None
        self._timeout_s = float(timeout_s)
        self._context = None
        self._socket = None
        self._command_socket = None
        self._request_window = request_window
        self._prefetch_before_decode = prefetch_before_decode
        self._pending: OrderedDict[bytes, float] = OrderedDict()
        self._image_mode: bool | None = None
        self._camera_recording_id: str | None = None
        self._client_id = uuid4().hex
        self._command_sequence = 0
        self._command_context: CommandIdentity | None = None
        self._last_snapshot: HostSnapshot | None = None
        self._command_keys: frozenset[str] = frozenset()
        self._model_keys: dict[str, frozenset[str]] = {}
        self._closed = False
        self._thread_id: int | None = None

    def __enter__(self) -> HostClient:
        self._check_thread()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def client_id(self) -> str:
        return self._client_id

    @property
    def software_version(self) -> dict:
        """Return an independent source comparison for the latest successful read.

        A failed read or a closed connection clears the Host details. This
        diagnostic does not establish connection health or authorize commands.
        """
        host = self._host_software
        remote_digest = host["source_sha256"] if host is not None else None
        status = "unconfirmed"
        if self._local_digest is not None and remote_digest is not None:
            status = "matching" if self._local_digest == remote_digest else "different"
        return {
            "status": status,
            "pc": self._software.copy(),
            "host": dict.fromkeys(_SOFTWARE_LABELS) | host if host is not None else None,
        }

    def _check_thread(self) -> None:
        if self._closed:
            raise RuntimeError("Client is closed")
        current = threading.get_ident()
        if self._thread_id is not None and self._thread_id != current:
            raise RuntimeError("Use a separate client for each thread")
        self._thread_id = current

    def _connect(self, zmq) -> None:
        if self._context is None:
            self._context = zmq.Context()
        if self._socket is None:
            self._socket = self._context.socket(zmq.DEALER)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.setsockopt(zmq.IMMEDIATE, 1)
            self._socket.setsockopt(zmq.SNDHWM, self._request_window)
            self._socket.setsockopt(zmq.RCVHWM, self._request_window)
            self._socket.setsockopt(zmq.MAXMSGSIZE, MAX_FRAME_BYTES)
            self._socket.connect(self._endpoint)

    def _invalidate_requests(self) -> None:
        self._pending.clear()
        self._command_context = None
        self._command_keys = frozenset()
        self._last_snapshot = None
        self._host_software = None

    def _discard_socket(self, *, discard_commands: bool = True) -> None:
        self._invalidate_requests()
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        if discard_commands and self._command_socket is not None:
            self._command_socket.close(linger=0)
            self._command_socket = None

    def _connect_commands(self, zmq) -> None:
        if self._command_socket is None:
            self._command_socket = self._context.socket(zmq.PUSH)
            self._command_socket.setsockopt(zmq.CONFLATE, 1)
            self._command_socket.setsockopt(zmq.LINGER, 0)
            self._command_socket.setsockopt(zmq.IMMEDIATE, 1)
            self._command_socket.connect(self._command_endpoint)

    def connect_control(self) -> HostSnapshot:
        """Source 5 s startup handshake; connect both channels without sending motion.

        Normal reads retain timeout_s. State-only consumers need not call this
        method and never open a command socket.
        """
        self._check_thread()
        if self._expected_model is None:
            raise CommandRejectedError("Set expected_model before connecting for control")
        import zmq

        deadline = time.monotonic() + 5.0
        try:
            self._connect(zmq)
            self._connect_commands(zmq)
            snapshot = self._read(
                include_images=False, timeout_s=max(0.0, deadline - time.monotonic())
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._command_socket.poll(
                max(1, math.ceil(remaining * 1000)), zmq.POLLOUT
            ):
                raise ConnectionError(
                    f"Command channel unavailable: {self._command_endpoint}; no command sent"
                )
            return snapshot
        except zmq.ZMQError as exc:
            self._discard_socket()
            raise ConnectionError("Host connection failed; no command sent") from exc
        except (ProtocolError, ResponseTimeoutError, ConnectionError):
            self._discard_socket()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._check_thread()
        self._discard_socket()
        if self._context is not None:
            self._context.term()
            self._context = None
        self._closed = True

    @staticmethod
    def _remaining_ms(deadline: float) -> int:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ResponseTimeoutError("Host response deadline exceeded")
        return max(1, math.ceil(remaining * 1000))

    def _fill_requests(self, zmq, *, ordered: bool = False) -> None:
        # Ordinary read() changes mode by discarding pending tokens; only the
        # ordered recorder can retain a full window of consumable camera groups.
        window = (
            1
            if self._image_mode and self._camera_recording_id and not ordered
            else self._request_window
        )
        while len(self._pending) < window:
            token = encode_request(uuid4().hex, include_images=self._image_mode)
            if self._image_mode and self._camera_recording_id is not None:
                token = token.split(b":")[0] + f":{self._camera_recording_id}:record".encode(
                    "ascii"
                )
            started = time.monotonic()
            try:
                self._socket.send(token, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            self._pending[token] = started

    def set_recording_cameras(self, enabled: bool) -> None:
        """Start a new episode cursor, or return to realtime camera requests.

        Resets only pending request bookkeeping while keeping the DEALER socket
        identity intact, so the Host cursor stays keyed to this connection. Each
        enable call starts a new episode, even if already enabled.
        """
        self._check_thread()
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        self._camera_recording_id = uuid4().hex if enabled else None
        self._pending.clear()

    def prefetch(self, *, include_images: bool = False) -> None:
        """Overlap the next request with application work without waiting for I/O.

        This latest-mode helper never prefetches recording camera groups.
        The recorder uses read_recording() to preserve mixed request ordering.
        """
        self._check_thread()
        if type(include_images) is not bool:
            raise ValueError("include_images must be a bool")
        if self._socket is None or (include_images and self._camera_recording_id):
            return
        import zmq

        if self._image_mode != include_images:
            self._pending.clear()
        self._image_mode = include_images
        try:
            self._fill_requests(zmq)
        except zmq.ZMQError as exc:
            self._discard_socket()
            raise ConnectionError(f"Host transport failed: {exc}") from exc

    def _bind_command_context(self, snapshot: HostSnapshot) -> None:
        self._check_software_version(snapshot)
        self._last_snapshot = snapshot
        self._command_context = None
        self._command_keys = frozenset()
        context = decode_command_context(snapshot.payload, client_id=self._client_id)
        if context is None:
            return
        try:
            if snapshot.robot_model not in self._model_keys:
                self._model_keys[snapshot.robot_model] = command_target_keys(snapshot.robot_model)
        except (TypeError, ValueError, KeyError):
            return
        self._command_keys = self._model_keys[snapshot.robot_model]
        self._command_context = context
        snapshot._command_context = context

    def _check_software_version(self, snapshot: HostSnapshot) -> None:
        remote = snapshot.payload.get("_software")
        # Preserve omitted fields for older Hosts so unchanged replies reuse this copy.
        if not _software_v1(remote):
            self._host_software = None
        elif remote != self._host_software:
            self._host_software = {
                "schema_version": 1,
                "source_sha256": _source_digest(remote),
                **(
                    {"control_sha256": _source_digest(remote, "control_sha256")}
                    if "control_sha256" in remote else {}
                ),
                **{
                    name: remote[name] if isinstance(remote[name], str) else None
                    for name in _SOFTWARE_LABELS
                    if name in remote
                },
            }

        # A branch or package change updates the report without repeating a warning.
        remote_digest = self._host_software["source_sha256"] if self._host_software else None
        control = self._host_software.get("control_sha256") if self._host_software else None
        safety = snapshot.payload.get("_safety", {})
        supported = supports_control_protocol(safety)
        key = (safety.get("host_session_id"), remote_digest, control, supported)
        if key == self._software_warning_key:
            return
        self._software_warning_key = key
        if not supported:
            logger.warning(
                "Unsupported Host control protocol (expected version %s). Control disabled.",
                CONTROL_PROTOCOL_VERSION,
            )
        elif self._local_control and control:
            if self._local_control != control:
                logger.warning(
                    "PC/Host control code mismatch (PC %.12s, Host %.12s). "
                    "Review hardware and safety changes before operating.",
                    self._local_control,
                    control,
                )
        elif self._local_digest is None or remote_digest is None:
            logger.warning(
                "Cannot verify PC/Host code versions: PC %s; Host %s. "
                "Use updated installations on both sides to enable this check.",
                _software_label(self._software),
                _software_label(remote),
            )
        elif self._local_digest != remote_digest:
            logger.warning(
                "PC/Host code mismatch: PC %s; Host %s. "
                "Sync both installations and restart Host and client.",
                _software_label(self._software),
                _software_label(remote),
            )

    def read(
        self, *, include_images: bool = False, timeout_s: float | None = None
    ) -> HostSnapshot:
        """Return the newest matching reply in a bounded ready batch, or raise.

        The deadline bounds this receive call, not time spent prefetched or sensor age. Host clocks
        and telemetry validity remain explicitly available in the returned payload.
        No cached state is returned here. Recording cursors retain ordered reads.
        """
        if timeout_s is None:
            timeout_s = self._timeout_s
        elif type(timeout_s) not in (float, int) or not 0 < timeout_s <= 60:
            raise ValueError("timeout_s must be in (0, 60]")
        return self._read(include_images=include_images, timeout_s=timeout_s)

    def read_recording(self, *, include_images: bool = False) -> HostSnapshot:
        """Consume the oldest pending reply in FIFO order and refill before decoding.

        include_images selects newly queued requests, not the reply being consumed.
        Mixed state/image requests remain ordered; returned images always belong
        to the matched token. Episode boundaries use set_recording_cameras().
        """
        return self._read(include_images=include_images, timeout_s=self._timeout_s, ordered=True)

    def refresh(
        self, *, include_images: bool = False, timeout_s: float | None = None
    ) -> HostSnapshot:
        """Discard prefetched replies, retaining bounded command context on timeout.

        Only a decoded response updates feedback age and ownership. A failed
        refresh does not renew either; send_command still enforces their validity.
        """
        self._check_thread()
        if include_images and self._camera_recording_id is not None:
            raise ValueError("Use read_recording for ordered camera requests")
        if timeout_s is not None:
            if type(timeout_s) not in (float, int) or not 0 < timeout_s <= 60:
                raise ValueError("timeout_s must be in (0, 60]")
            timeout_s = min(timeout_s, self._timeout_s)
        self._pending.clear()
        return self.read(include_images=include_images, timeout_s=timeout_s)

    def _read(
        self, *, include_images: bool, timeout_s: float, ordered: bool = False
    ) -> HostSnapshot:
        self._check_thread()
        if type(include_images) is not bool:
            raise ValueError("include_images must be a bool")
        try:
            import zmq
        except ImportError as exc:
            raise ImportError("The Host client requires the SDK's 'zmq' extra.") from exc
        now = time.monotonic()
        deadline = now + timeout_s
        request_lifetime_s = (
            self._last_snapshot.payload.get("_safety", {}).get("command_watchdog_timeout_s", 1.0)
            if self._last_snapshot is not None
            else max(1.0, timeout_s)
        )
        if not ordered:
            # A poll timeout is not request expiry. Keep delayed replies usable,
            # but release slots occupied by lost or already stale requests.
            self._pending = OrderedDict(
                (token, started)
                for token, started in self._pending.items()
                if now - started < request_lifetime_s
            )
        if self._image_mode != include_images and not ordered:
            # Keep the Host's (DEALER identity, episode UUID) camera cursor alive
            # across multirate state/image requests. Old tokens are discarded below.
            self._pending.clear()
        self._image_mode = include_images
        try:
            self._connect(zmq)
            self._fill_requests(zmq, ordered=ordered)
            while not self._pending:
                if not self._socket.poll(self._remaining_ms(deadline), zmq.POLLOUT):
                    raise ResponseTimeoutError("Could not send request before deadline")
                self._fill_requests(zmq, ordered=ordered)
            selected = None
            extra_reads = 0
            while True:
                if selected is None:
                    if not self._socket.poll(self._remaining_ms(deadline), zmq.POLLIN):
                        raise ResponseTimeoutError("Host did not respond before deadline")
                else:
                    # Do not wait for future frames or drain indefinitely. Defer
                    # replenishment until this batch ends so instant replies to
                    # new requests cannot keep this read busy forever.
                    if (
                        ordered
                        or self._camera_recording_id is not None
                        or extra_reads >= self._request_window - 1
                        or not self._socket.poll(0, zmq.POLLIN)
                    ):
                        break
                    extra_reads += 1
                parts = []
                size = 0
                while True:
                    part = self._socket.recv(flags=zmq.NOBLOCK)
                    parts.append(part)
                    size += len(part)
                    if len(parts) > MAX_MESSAGE_FRAMES or size > MAX_MESSAGE_BYTES:
                        raise ProtocolError("Multipart response exceeds the size limit")
                    if not self._socket.getsockopt(zmq.RCVMORE):
                        break
                received = time.monotonic()
                token = parts[0]
                if token not in self._pending:
                    continue
                if ordered and token != next(iter(self._pending)):
                    continue
                started = self._pending[token]
                # A newer response supersedes earlier unanswered requests, as in the ROS client.
                while self._pending:
                    candidate, _ = self._pending.popitem(last=False)
                    if candidate == token:
                        break
                if not ordered and received - started >= request_lifetime_s:
                    if selected is None:
                        self._fill_requests(zmq)
                    continue
                # Popping through token above means an older/out-of-order reply
                # cannot replace this selection, even if request times are equal.
                selected = parts, token, started, received
            if ordered or (
                self._prefetch_before_decode and not (include_images and self._camera_recording_id)
            ):
                self._fill_requests(zmq, ordered=ordered)
            parts, token, started, received = selected
            payload, images = decode_reply(
                parts,
                token=token,
                expected_model=self._expected_model,
                include_images=not token.endswith(b":state") if ordered else include_images,
            )
            snapshot = HostSnapshot(payload, images, started, received)
            self._bind_command_context(snapshot)
            return snapshot
        except zmq.ZMQError as exc:
            self._discard_socket()
            raise ConnectionError(f"Host transport failed: {exc}") from exc
        except ResponseTimeoutError:
            self._host_software = None
            # Ordered recording keeps its existing cursor recovery semantics.
            # Realtime readers can consume a delayed reply on their next poll.
            if ordered:
                self._pending.clear()
            raise
        except ProtocolError:
            self._discard_socket()
            raise

    def send_command(
        self, targets: Mapping[str, float], *, based_on: HostSnapshot
    ) -> CommandIdentity | None:
        """Queue one command in deployed units, without a motion acknowledgement.

        based_on must retain this client's current Host session/epoch. The latest
        validated feedback, not the policy input's age, bounds blind control.
        Applications must validate inference results against the current context
        before sending them. Contact telemetry does not prohibit submission;
        gripper contact limits and sustained overcurrent stops remain on Host.
        Returns None on prolonged feedback loss or temporary backpressure without
        closing the connection or retrying the target. Call connect_control()
        before starting a control loop.
        """
        self._check_thread()
        if self._expected_model is None:
            raise CommandRejectedError("Set expected_model before sending motor commands")
        if (
            not isinstance(based_on, HostSnapshot)
            or self._command_context is None
            or based_on._command_context != self._command_context
        ):
            raise CommandRejectedError("Command requires this client's current Host session/epoch")
        identity = CommandIdentity(
            self._client_id,
            self._command_sequence + 1,
            self._command_context.host_session_id,
            self._command_context.control_epoch,
        )
        if not control_feedback_valid(self._last_snapshot):
            return None
        keys = self._command_keys
        if IDLE_LEASE in targets and based_on.payload.get("_safety", {}).get(
            "supports_idle_lease"
        ) is True:
            keys = keys | {IDLE_LEASE}
        encoded = encode_command(targets, identity, allowed_targets=keys)
        self._command_sequence = identity.sequence
        import zmq

        try:
            self._connect_commands(zmq)
            self._command_socket.send(encoded, flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        except zmq.ZMQError as exc:
            self._discard_socket()
            raise ConnectionError("Command transport failed; command was not queued") from exc
        except ConnectionError:
            self._discard_socket()
            raise
        return identity
