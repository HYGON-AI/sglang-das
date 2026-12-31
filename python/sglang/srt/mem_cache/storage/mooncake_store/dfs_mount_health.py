"""POSIX DFS mount inspection and one launcher-owned service per node.

Only the service invokes Mooncake mount inspection. Subscribers exchange
control/state messages over an authenticated loopback socket; they never inspect
the filesystem themselves.
No mount/proc records survive an inspection round.
"""

import atexit
import importlib
import json
import logging
import os
import posixpath
import secrets
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)
PRESENT = "PRESENT"
MISSING = "MISSING"
ERROR = "ERROR"
_MAX_MESSAGE = 65536
_MOUNT_IPC_SERVER_TIMEOUT_S = 1.0
_MOUNT_IPC_CLIENT_TIMEOUT_S = 2.0
_MOUNT_ENDPOINT_ENV = "_SGLANG_MOONCAKE_DFS_MOUNT_ENDPOINT"
_launch_environment_lock = threading.RLock()


def mount_check_enabled(disabled: bool = False) -> bool:
    return not disabled and os.environ.get("MOONCAKE_DFS_FS_ADAPTER") == "posix"


def mount_check_disabled(server_args) -> bool:
    # Ray actors may run on another host or in another mount namespace. The
    # launcher's loopback endpoint and mount evidence cannot be used there.
    return bool(
        getattr(server_args, "disable_mooncake_dfs_mount_check", False)
        or getattr(server_args, "use_ray", False)
    )


def split_dfs_path(root: str) -> tuple[str, ...]:
    if not root or not root.startswith("/"):
        raise ValueError("MOONCAKE_DFS_ROOT_DIR must be a nonempty absolute path")
    root = posixpath.normpath("/" + root.lstrip("/"))
    parts = root.strip("/").split("/") if root != "/" else []
    return tuple("/" + "/".join(parts[:i]) for i in range(1, len(parts) + 1))


def resolve_mount_root() -> str | None:
    """Resolve explicit POSIX roots without guessing the native package default.

    Native packages can supply their own default. When neither environment
    variable specifies a root, retain native I/O probes and skip mount inspection.
    """
    root = os.environ.get("MOONCAKE_DFS_ROOT_DIR") or os.environ.get(
        "MOONCAKE_DISTRIBUTED_ROOT_DIR"
    )
    if not root:
        logger.warning(
            "No explicit Mooncake DFS root is configured; skipping mount inspection "
            "because the native default is unknown. DFS I/O health probes remain enabled"
        )
        return None
    try:
        if "\x00" in root:
            raise ValueError("DFS root contains a null byte")
        root = posixpath.abspath(root)
        split_dfs_path(root)
        return root
    except (OSError, ValueError) as exc:
        logger.warning(
            "Cannot resolve Mooncake DFS root for mount inspection: %s; "
            "skipping mount inspection and retaining DFS I/O health probes",
            exc,
        )
        return None


@dataclass(frozen=True)
class MountCheckResult:
    status: str
    reason: str


def check_mount_once(root: str) -> MountCheckResult:
    """Delegate mount rules to Mooncake; older native packages fail open."""
    try:
        native = importlib.import_module("mooncake.store")
        check = getattr(native, "check_dfs_mount", None)
    except (ImportError, AttributeError):
        check = None
    except Exception as exc:
        return MountCheckResult(ERROR, f"Cannot load Mooncake mount interface: {exc}")
    if not callable(check):
        return MountCheckResult(
            PRESENT, "Mooncake has no check_dfs_mount interface; skipping inspection"
        )
    try:
        status, reason = check(root)
        if status not in (PRESENT, MISSING, ERROR):
            raise ValueError(f"Unknown Mooncake mount status: {status!r}")
        return MountCheckResult(status, reason)
    except Exception as exc:
        return MountCheckResult(
            ERROR, f"Mooncake mount inspection failed: {type(exc).__name__}: {exc}"
        )


def _mount_view() -> str:
    # This stat is on procfs, never on the DFS data path.
    try:
        return str(os.stat("/proc/self/ns/mnt").st_ino)
    except FileNotFoundError:
        return "unavailable"


def _set_deadline(stream: socket.socket, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("DFS mount IPC message deadline exceeded")
    stream.settimeout(remaining)


def _receive(stream: socket.socket, deadline: float | None = None) -> dict:
    if deadline is None:
        deadline = time.monotonic() + _MOUNT_IPC_CLIENT_TIMEOUT_S
    data = bytearray()
    while b"\n" not in data:
        _set_deadline(stream, deadline)
        block = stream.recv(4096)
        if not block:
            raise ConnectionError("Mount service closed the connection")
        data.extend(block)
        if len(data) > _MAX_MESSAGE:
            raise ValueError("Mount service message exceeds size limit")
    return json.loads(data.split(b"\n", 1)[0])


def _send(stream: socket.socket, message: dict, deadline: float | None = None) -> None:
    if deadline is not None:
        _set_deadline(stream, deadline)
    stream.sendall(json.dumps(message).encode() + b"\n")


class MountHealthService:
    """One instance owned by the launcher, not by an individual subscriber.

    The first subscriber supplies the already-resolved shared probe settings.
    Later subscribers must agree, rather than silently using different limits.
    The same thread handles registrations, inspections and state publication.
    """

    def __init__(self):
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(128)
        self._listener.settimeout(0.2)
        self._token = secrets.token_hex(32)
        self.endpoint = json.dumps([self._listener.getsockname()[1], self._token])
        self._view = _mount_view()
        self._stop = threading.Event()
        self._thread = None
        self._config = None
        self._directories = ()
        self._root = ""
        self.mount_present = False
        self._successes = 0
        self._failures = 0
        self._first = True
        self._next_check = 0.0
        self._last_diagnostic = 0.0
        self._last_iteration_warning = float("-inf")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="mooncake-dfs-mount-check", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._listener.close()

    def _configure(self, request: dict) -> None:
        if request["view"] != self._view:
            raise ValueError(
                "DFS mount service and subscriber have different mount views"
            )
        root = request["root"]
        directories = split_dfs_path(root)
        config = {
            key: int(request["config"][key])
            for key in ("probe_interval_s", "failure_threshold", "success_threshold")
        }
        if any(value <= 0 for value in config.values()):
            raise ValueError("DFS mount health settings must be positive")
        if self._config is not None:
            if self._directories != directories or config != self._config:
                raise ValueError(
                    "DFS mount subscribers must share a root and health settings"
                )
            return
        self._root = root
        self._directories = directories
        self._config = config
        logger.info(
            "DFS mount service initial state=false root=%s config=%s", root, config
        )
        self._inspect()

    def _inspect(self) -> None:
        try:
            result = check_mount_once(self._root)
        except Exception as exc:
            result = MountCheckResult(ERROR, f"Unexpected inspection failure: {exc}")
        self._record_result(result)
        self._next_check = time.monotonic() + self._config["probe_interval_s"]

    def _record_result(self, result: MountCheckResult) -> None:
        old = self.mount_present
        first = self._first
        self._first = False
        if result.status == PRESENT:
            self._successes = min(
                self._successes + 1, self._config["success_threshold"]
            )
            self._failures = 0
            if first or self._successes >= self._config["success_threshold"]:
                self.mount_present = True
        else:
            self._successes = 0
            self._failures = min(self._failures + 1, self._config["failure_threshold"])
            if self._failures >= self._config["failure_threshold"]:
                self.mount_present = False
            now = time.monotonic()
            if now - self._last_diagnostic >= 60:
                logger.warning(
                    "DFS mount inspection root=%s result=%s reason=%s",
                    self._root,
                    result.status,
                    result.reason,
                )
                self._last_diagnostic = now
        if old != self.mount_present:
            logger.warning(
                "DFS mount state changed: %s -> %s root=%s result=%s reason=%s "
                "successes=%s failures=%s success_threshold=%s failure_threshold=%s first_success_bypass=%s",
                old,
                self.mount_present,
                self._root,
                result.status,
                result.reason,
                self._successes,
                self._failures,
                self._config["success_threshold"],
                self._config["failure_threshold"],
                first and result.status == PRESENT,
            )

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self._config is not None and time.monotonic() >= self._next_check:
                    self._inspect()
                try:
                    connection, _ = self._listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    deadline = time.monotonic() + _MOUNT_IPC_SERVER_TIMEOUT_S
                    request = _receive(connection, deadline)
                    if not secrets.compare_digest(
                        request.get("token", ""), self._token
                    ):
                        continue
                    try:
                        self._configure(request)
                        response = {"present": self.mount_present}
                    except (ValueError, KeyError, TypeError) as exc:
                        response = {"error": str(exc)}
                    _send(connection, response, deadline)
            except Exception:
                now = time.monotonic()
                if not self._stop.is_set() and now - self._last_iteration_warning >= 60:
                    self._last_iteration_warning = now
                    logger.exception("DFS mount service iteration failed")


def start_mount_service(server_args):
    """Start a node-local service only for configured Mooncake storage users."""
    uses_mooncake = (
        getattr(server_args, "hicache_storage_backend", None) == "mooncake"
        and (
            getattr(server_args, "enable_hierarchical_cache", False)
            or getattr(
                server_args, "disaggregation_decode_enable_offload_kvcache", False
            )
        )
    ) or (
        getattr(server_args, "enable_unified_cache_external_linker", False)
        and getattr(server_args, "unified_cache_external_linker_backend", None)
        == "mooncake"
    )
    if not uses_mooncake:
        return None
    if not mount_check_enabled(
        getattr(server_args, "disable_mooncake_dfs_mount_check", False)
    ):
        return None
    if (
        os.environ.get("MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR")
        != "distributed_storage_backend"
    ):
        return None
    if mount_check_disabled(server_args):
        logger.warning(
            "Skipping launcher-local DFS mount inspection under Ray because "
            "scheduler actors may run on other nodes; DFS I/O health probes remain enabled"
        )
        return None
    # Each non-Ray launcher spawns only its node's schedulers. Each node gets
    # its own loopback endpoint, independent of the total number of nodes.
    service = MountHealthService()
    service.start()
    atexit.register(service.close)
    return service


@contextmanager
def mount_service_environment(service):
    """Expose the private endpoint only while spawning this launcher's children.

    Spawned schedulers (and their children) retain their inherited value for
    runtime storage attachment. Restore the parent even on launch failure so
    later engines cannot inherit a closed service or another engine's token.
    Serialize these scopes because the process environment is shared by threads.
    """
    with _launch_environment_lock:
        previous = os.environ.get(_MOUNT_ENDPOINT_ENV)
        try:
            if service is None:
                os.environ.pop(_MOUNT_ENDPOINT_ENV, None)
            else:
                os.environ[_MOUNT_ENDPOINT_ENV] = service.endpoint
            yield
        finally:
            if previous is None:
                os.environ.pop(_MOUNT_ENDPOINT_ENV, None)
            else:
                os.environ[_MOUNT_ENDPOINT_ENV] = previous


def inherited_mount_endpoint() -> str | None:
    """Read scheduler-only launch state, never public ServerArgs configuration."""
    return os.environ.get(_MOUNT_ENDPOINT_ENV)


class MountHealthSubscriber:
    """A rank-local IPC subscriber; this thread performs no mount inspection."""

    def __init__(
        self,
        endpoint: str,
        root: str,
        config: dict,
        on_state: Callable[[bool], None],
        on_ipc_state: Callable[[bool], None] | None = None,
    ):
        split_dfs_path(root)
        self._port, self._token = json.loads(endpoint)
        self._request = {
            "token": self._token,
            "view": _mount_view(),
            "root": root,
            "config": config,
        }
        self._on_state = on_state
        self._on_ipc_state = on_ipc_state or (lambda _: None)
        self._interval_s = config["probe_interval_s"]
        self._failure_timeout_s = config["failure_threshold"] * self._interval_s
        self._failure_since = None
        self._stop = threading.Event()
        self._thread = None
        self._last_diagnostic = float("-inf")
        self._last_callback_warning = float("-inf")

    def _fetch(self) -> bool:
        deadline = time.monotonic() + _MOUNT_IPC_CLIENT_TIMEOUT_S
        with socket.create_connection(
            ("127.0.0.1", self._port), timeout=_MOUNT_IPC_CLIENT_TIMEOUT_S
        ) as stream:
            _send(stream, self._request, deadline)
            response = _receive(stream, deadline)
        if "error" in response:
            raise ValueError(response["error"])
        if type(response["present"]) is not bool:
            raise ValueError("DFS mount service returned an invalid mount state")
        return response["present"]

    def start(self) -> None:
        if self._thread is not None:
            return
        # The manager starts fail-closed. IPC failure is not evidence of an
        # unmount, and registration failures must not prevent startup.
        self.poll_once()
        self._thread = threading.Thread(
            target=self._run, name="mooncake-dfs-mount-subscriber", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)

    def poll_once(self) -> None:
        started = time.monotonic()
        try:
            present = self._fetch()
        except Exception:
            now = time.monotonic()
            if self._failure_since is None:
                self._failure_since = started
            if now - self._last_diagnostic >= 60:
                logger.warning(
                    "DFS mount service unavailable; closing DFS access only after "
                    "%.1fs of continuous IPC failure",
                    self._failure_timeout_s,
                    exc_info=True,
                )
                self._last_diagnostic = now
            if now - self._failure_since >= self._failure_timeout_s:
                self._on_ipc_state(False)
            return
        self._failure_since = None
        # Deliver explicit mount evidence before lifting the IPC restriction.
        self._on_state(present)
        self._on_ipc_state(True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self.poll_once()
            except Exception:
                # Retry policy application even when the state did not change.
                now = time.monotonic()
                if now - self._last_callback_warning >= 60:
                    self._last_callback_warning = now
                    logger.exception("DFS mount subscriber policy application failed")


_standalone_lock = threading.Lock()
_standalone_service = None


def standalone_mount_endpoint() -> str:
    """Single-process integrations share a service until process shutdown."""
    global _standalone_service
    with _standalone_lock:
        if _standalone_service is None:
            _standalone_service = MountHealthService()
            _standalone_service.start()
            atexit.register(_standalone_service.close)
        return _standalone_service.endpoint
