"""CPU tests for the native mount adapter and cross-process subscription."""

import argparse
import ast
import importlib.util
import multiprocessing
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_ROOT = Path(__file__).parents[4]
_STORE = _ROOT / "python/sglang/srt/mem_cache/storage/mooncake_store"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mount = _load(
    "sglang.srt.mem_cache.storage.mooncake_store.dfs_mount_health",
    _STORE / "dfs_mount_health.py",
)
health = _load("mount_test_dfs_health", _STORE / "dfs_health.py")
ci = _load("mount_test_ci_register", _ROOT / "python/sglang/test/ci/ci_register.py")
ci.register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CONFIG = {"probe_interval_s": 5, "failure_threshold": 2, "success_threshold": 2}
POSIX_DFS_ENV = {
    "MOONCAKE_DFS_FS_ADAPTER": "posix",
    "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "distributed_storage_backend",
}


def _launcher_args(**overrides):
    values = dict(
        nnodes=2,
        hicache_storage_backend="mooncake",
        enable_hierarchical_cache=True,
        disaggregation_decode_enable_offload_kvcache=False,
        enable_unified_cache_external_linker=False,
        unified_cache_external_linker_backend="mooncake",
        disable_mooncake_dfs_mount_check=False,
        use_ray=False,
    )
    return SimpleNamespace(**dict(values, **overrides))


def _rank_fetch(endpoint, queue):
    subscriber = mount.MountHealthSubscriber(
        endpoint, "/dfs/path", CONFIG, lambda _: None
    )
    queue.put(
        (os.getpid(), subscriber._fetch(), [t.name for t in threading.enumerate()])
    )


def _rank_fetch_inherited(expected_endpoint, ready, queue):
    # Read after the parent has restored its environment, as runtime storage
    # attachment does long after scheduler creation.
    if not ready.wait(10):
        raise RuntimeError("Parent did not finish launching")
    endpoint = mount.inherited_mount_endpoint()
    subscriber = mount.MountHealthSubscriber(
        endpoint, "/dfs/path", CONFIG, lambda _: None
    )
    queue.put((endpoint == expected_endpoint, subscriber._fetch()))


class MountInspectionTest(unittest.TestCase):
    def test_normalizes_and_splits_without_filesystem_access(self):
        self.assertEqual(
            mount.split_dfs_path("//dir1//dir2/dir3/"),
            ("/dir1", "/dir1/dir2", "/dir1/dir2/dir3"),
        )
        for root in ("", "relative/path"):
            with self.assertRaises(ValueError):
                mount.split_dfs_path(root)

    def test_delegates_all_native_results_with_only_dfs_root(self):
        for status in (mount.PRESENT, mount.MISSING, mount.ERROR):
            with self.subTest(status=status):
                native = SimpleNamespace(
                    check_dfs_mount=Mock(return_value=(status, "native diagnostic"))
                )
                with patch.object(
                    mount.importlib, "import_module", return_value=native
                ):
                    result = mount.check_mount_once("/mnt/dir1/dir2/dir3")
                self.assertEqual(
                    result, mount.MountCheckResult(status, "native diagnostic")
                )
                native.check_dfs_mount.assert_called_once_with(
                    "/mnt/dir1/dir2/dir3"
                )

    def test_root_directory_is_forwarded(self):
        native = SimpleNamespace(
            check_dfs_mount=Mock(return_value=(mount.PRESENT, "root"))
        )
        with patch.object(mount.importlib, "import_module", return_value=native):
            self.assertEqual(mount.check_mount_once("/").status, mount.PRESENT)
        self.assertEqual(native.check_dfs_mount.call_args.args[0], "/")

    def test_old_or_absent_package_is_success_without_reading_proc(self):
        for native in (SimpleNamespace(), SimpleNamespace(check_dfs_mount=None)):
            with patch.object(mount.importlib, "import_module", return_value=native):
                self.assertEqual(
                    mount.check_mount_once("/dfs").status, mount.PRESENT
                )
        for error in (ImportError("old wheel"), AttributeError("missing symbol")):
            with patch.object(mount.importlib, "import_module", side_effect=error):
                self.assertEqual(
                    mount.check_mount_once("/dfs").status, mount.PRESENT
                )

    def test_native_errors_and_invalid_results_do_not_escape(self):
        for response in (RuntimeError("native failure"), ("INVALID", "bad"), None):
            check = Mock()
            if isinstance(response, Exception):
                check.side_effect = response
            else:
                check.return_value = response
            with patch.object(
                mount.importlib,
                "import_module",
                return_value=SimpleNamespace(check_dfs_mount=check),
            ):
                self.assertEqual(mount.check_mount_once("/dfs").status, mount.ERROR)

    def test_service_forwards_full_dfs_root_to_native(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        native = SimpleNamespace(
            check_dfs_mount=Mock(return_value=(mount.PRESENT, "ancestor mounted"))
        )
        with patch.object(mount.importlib, "import_module", return_value=native):
            service.start()
            subscriber = mount.MountHealthSubscriber(
                service.endpoint, "/mnt/dir1/dir2/dir3", CONFIG, lambda _: None
            )
            self.assertTrue(subscriber._fetch())
        native.check_dfs_mount.assert_called_once_with("/mnt/dir1/dir2/dir3")

    def test_missing_interface_service_thread_keeps_running(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount.importlib, "import_module", return_value=SimpleNamespace()
        ):
            service.start()
            subscriber = mount.MountHealthSubscriber(
                service.endpoint, "/dfs/path", CONFIG, lambda _: None
            )
            self.assertTrue(subscriber._fetch())
            self.assertTrue(subscriber._fetch())
            self.assertTrue(service._thread.is_alive())


class MountRootCompatibilityTest(unittest.TestCase):
    def test_new_root_takes_precedence_over_legacy_root(self):
        with patch.dict(
            os.environ,
            {
                "MOONCAKE_DFS_ROOT_DIR": "/new/root",
                "MOONCAKE_DISTRIBUTED_ROOT_DIR": "/legacy/root",
            },
            clear=True,
        ):
            self.assertEqual(mount.resolve_mount_root(), "/new/root")

    def test_legacy_root_is_used_when_new_root_is_missing_or_empty(self):
        for env in (
            {"MOONCAKE_DISTRIBUTED_ROOT_DIR": "/legacy/root"},
            {
                "MOONCAKE_DFS_ROOT_DIR": "",
                "MOONCAKE_DISTRIBUTED_ROOT_DIR": "/legacy/root",
            },
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(mount.resolve_mount_root(), "/legacy/root")

    def test_relative_roots_are_resolved_against_the_process_cwd(self):
        for name in ("MOONCAKE_DFS_ROOT_DIR", "MOONCAKE_DISTRIBUTED_ROOT_DIR"):
            with (
                self.subTest(name=name),
                patch.dict(os.environ, {name: "data/../dfs"}, clear=True),
                patch.object(mount.os, "getcwd", return_value="/work"),
            ):
                self.assertEqual(mount.resolve_mount_root(), "/work/dfs")

    def test_unknown_native_default_skips_mount_inspection_with_a_warning(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertLogs(mount.logger, level="WARNING") as logs,
        ):
            self.assertIsNone(mount.resolve_mount_root())
        self.assertIn("native default is unknown", " ".join(logs.output))

    def test_cwd_resolution_failure_does_not_block_startup(self):
        with (
            patch.dict(os.environ, {"MOONCAKE_DFS_ROOT_DIR": "dfs"}, clear=True),
            patch.object(mount.os, "getcwd", side_effect=OSError("cwd unavailable")),
            self.assertLogs(mount.logger, level="WARNING"),
        ):
            self.assertIsNone(mount.resolve_mount_root())


class MountIpcProtocolTest(unittest.TestCase):
    def test_drip_feed_cannot_extend_the_message_deadline(self):
        clock = SimpleNamespace(now=0.0)
        timeouts = []

        def recv(size):
            clock.now += 0.2
            return b" "

        stream = SimpleNamespace(recv=recv, settimeout=timeouts.append)
        with patch.object(mount.time, "monotonic", side_effect=lambda: clock.now):
            with self.assertRaisesRegex(TimeoutError, "deadline exceeded"):
                mount._receive(stream, deadline=0.5)
        self.assertEqual(len(timeouts), 3)
        self.assertAlmostEqual(timeouts[-1], 0.1)

    def test_service_iteration_errors_are_rate_limited(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        attempts = []

        def accept():
            attempts.append(None)
            if len(attempts) == 3:
                service._stop.set()
            raise OSError("broken connection")

        with (
            patch.object(service, "_listener", SimpleNamespace(accept=accept)),
            self.assertLogs(mount.logger, level="ERROR") as logs,
        ):
            service._run()
        self.assertEqual(len(attempts), 3)
        self.assertEqual(len(logs.output), 1)

    def test_polling_uses_the_configured_probe_interval(self):
        subscriber = mount.MountHealthSubscriber(
            '[12345, "test"]', "/dfs/path", CONFIG, lambda _: None
        )
        waits = []

        def wait(interval):
            waits.append(interval)
            return len(waits) == 2

        with (
            patch.object(subscriber, "_stop", SimpleNamespace(wait=wait)),
            patch.object(subscriber, "poll_once") as poll,
        ):
            subscriber._run()
        self.assertEqual(waits, [CONFIG["probe_interval_s"]] * 2)
        poll.assert_called_once()


class MountStateTest(unittest.TestCase):
    def service(self, success=2, failure=2):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        service._config = dict(
            CONFIG, success_threshold=success, failure_threshold=failure
        )
        return service

    def record(self, service, status):
        service._record_result(mount.MountCheckResult(status, "test result"))

    def test_first_success_bypasses_threshold_and_logs(self):
        service = self.service(success=10)
        self.assertFalse(service.mount_present)
        with self.assertLogs(mount.logger) as logs:
            self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)
        self.assertIn("first_success_bypass=True", " ".join(logs.output))

    def test_first_failure_consumes_exception_then_recovery_needs_threshold(self):
        service = self.service()
        self.record(service, mount.MISSING)
        self.record(service, mount.PRESENT)
        self.assertFalse(service.mount_present)
        self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)

    def test_failures_and_successes_are_consecutive_with_error_counted(self):
        service = self.service()
        for status in (mount.PRESENT, mount.MISSING, mount.PRESENT, mount.ERROR):
            self.record(service, status)
        self.assertTrue(service.mount_present)
        with self.assertLogs(mount.logger) as logs:
            self.record(service, mount.MISSING)
        self.assertFalse(service.mount_present)
        self.assertIn("True -> False", " ".join(logs.output))
        self.record(service, mount.PRESENT)
        self.assertFalse(service.mount_present)
        self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)

    def test_custom_threshold_one(self):
        service = self.service(success=1, failure=1)
        for status, expected in (
            (mount.PRESENT, True),
            (mount.ERROR, False),
            (mount.PRESENT, True),
        ):
            self.record(service, status)
            self.assertEqual(service.mount_present, expected)

    def test_configuration_and_disable_gates(self):
        with patch.dict(os.environ, {"MOONCAKE_DFS_FS_ADAPTER": "posix"}, clear=True):
            self.assertTrue(mount.mount_check_enabled())
            self.assertFalse(mount.mount_check_enabled(True))
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mount.mount_check_enabled())

    def test_cli_flag_defaults_false_and_sets_true(self):
        # Load only the annotated flag declaration, avoiding GPU/server imports.
        source = ast.parse(
            (_ROOT / "python/sglang/srt/server_args.py").read_text(encoding="utf-8")
        )
        cls = next(
            n
            for n in source.body
            if isinstance(n, ast.ClassDef) and n.name == "ServerArgs"
        )
        field = next(
            n
            for n in cls.body
            if isinstance(n, ast.AnnAssign)
            and n.target.id == "disable_mooncake_dfs_mount_check"
        )
        self.assertIs(ast.literal_eval(field.value), False)
        args_util = _load(
            "mount_arg_utils", _ROOT / "python/sglang/srt/arg_groups/arg_utils.py"
        )
        from dataclasses import make_dataclass
        from typing import Annotated

        args_cls = make_dataclass(
            "MountArgs",
            [
                (
                    "disable_mooncake_dfs_mount_check",
                    Annotated[bool, args_util.Arg(help="disable")],
                    False,
                )
            ],
        )
        parser = argparse.ArgumentParser()
        args_util.add_cli_args_from_dataclass(parser, args_cls)
        self.assertFalse(parser.parse_args([]).disable_mooncake_dfs_mount_check)
        self.assertTrue(
            parser.parse_args(
                ["--disable-mooncake-dfs-mount-check"]
            ).disable_mooncake_dfs_mount_check
        )


class _Store:
    def __init__(self):
        self.policies = []
        self.fail_close = False
        self.probes = 0
        self.read_entered = threading.Event()
        self.read_release = None

    def set_dfs_access_policy(self, read, write):
        if self.fail_close and (read, write) == (False, False):
            self.fail_close = False
            return -1
        self.policies.append((read, write))
        return 0

    def probe_dfs_read(self):
        self.probes += 1
        self.read_entered.set()
        if self.read_release is not None:
            self.read_release.wait(2)
        return 0

    def probe_dfs_write(self):
        self.probes += 1
        return 0


class MountManagerIntegrationTest(unittest.TestCase):
    def manager(self, deferred=False):
        store = _Store()
        manager = health.MooncakeDfsHealthManager(
            store,
            CONFIG,
            defer_policy_application=deferred,
            mount_root="/dfs/path",
            mount_endpoint='[12345, "test"]',
        )
        self.addCleanup(manager.close)
        return store, manager

    def wait_for_policy(self, manager, expected):
        with manager._policy_condition:
            self.assertTrue(
                manager._policy_condition.wait_for(
                    lambda: manager._effective_policy == expected
                    and not manager._policy_dirty,
                    timeout=2,
                )
            )

    def test_ipc_failures_use_a_separate_deadline_and_preserve_io_evidence(self):
        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                store, manager = self.manager(deferred=deferred)
                subscriber = manager._mount_subscriber
                manager._on_mount_state(True)
                manager.probe_once()
                manager.probe_once()
                manager.apply_effective_policy(True, True)
                self.wait_for_policy(manager, (True, True))
                before = manager.snapshot()
                epoch = manager._mount_epoch
                clock = SimpleNamespace(now=100.0)
                # One successful response between failures restarts the timer.
                responses = [
                    OSError("IPC"),
                    True,
                    OSError("IPC"),
                    OSError("IPC"),
                    OSError("IPC"),
                    True,
                ]
                with (
                    patch.object(
                        mount.time, "monotonic", side_effect=lambda: clock.now
                    ),
                    patch.object(subscriber, "_fetch", side_effect=responses),
                    self.assertLogs(mount.logger, level="WARNING"),
                ):
                    subscriber.poll_once()
                    self.assertEqual(manager.local_policy(), (True, True))
                    clock.now = 109
                    subscriber.poll_once()
                    clock.now = 110
                    subscriber.poll_once()
                    clock.now = 119.9
                    subscriber.poll_once()
                    self.assertEqual(manager.local_policy(), (True, True))
                    clock.now = 120
                    subscriber.poll_once()
                    self.assertEqual(manager.local_policy(), (False, False))
                    manager.apply_effective_policy(True, True)
                    self.wait_for_policy(manager, (False, False))
                    self.assertEqual(manager.snapshot(), before)
                    self.assertEqual(manager._mount_epoch, epoch)
                    clock.now = 121
                    subscriber.poll_once()
                    self.assertEqual(manager.local_policy(), (True, True))
                    if deferred:
                        # Recovery still waits for fresh rank consensus.
                        self.wait_for_policy(manager, (False, False))
                        manager.apply_effective_policy(True, True)
                self.wait_for_policy(manager, (True, True))
                self.assertEqual(manager.snapshot(), before)

    def test_ipc_loss_fences_a_policy_update_already_in_flight(self):
        store, manager = self.manager(deferred=True)
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        entered = threading.Event()
        release = threading.Event()
        original = store.set_dfs_access_policy
        calls = []

        def apply(read, write):
            if (read, write) == (True, True):
                entered.set()
                self.assertTrue(release.wait(2))
            calls.append((threading.current_thread().name, read, write))
            return original(read, write)

        store.set_dfs_access_policy = apply
        manager.apply_effective_policy(True, True)
        try:
            self.assertTrue(entered.wait(1))
            manager._on_mount_ipc_state(False)
            self.assertEqual(manager.local_policy(), (False, False))
        finally:
            release.set()
        self.wait_for_policy(manager, (False, False))
        self.assertEqual(
            calls,
            [("mooncake-dfs-policy", True, True), ("mooncake-dfs-policy", False, False)],
        )
        self.assertEqual(store.policies[-1], (False, False))

    def test_explicit_mount_loss_during_ipc_outage_still_resets_io(self):
        _, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        epoch = manager._mount_epoch
        manager._on_mount_ipc_state(False)
        manager._on_mount_state(False)
        manager._on_mount_ipc_state(True)
        self.assertEqual(manager._mount_epoch, epoch + 1)
        self.assertEqual(manager.snapshot().read_successes, 0)
        manager._on_mount_state(True)
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (False, False))
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (True, True))

    def test_ipc_recovery_cannot_override_a_native_io_timeout(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        manager._on_mount_ipc_state(False)
        count = store.probes
        # Native probes still supply fresh health evidence during IPC loss.
        manager.probe_once()
        self.assertGreater(store.probes, count)
        self.assertEqual(manager.local_policy(), (False, False))
        manager.report_operation_timeout("write", -1)
        manager._on_mount_state(True)
        manager._on_mount_ipc_state(True)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))

    def test_initial_false_pauses_probes_and_clamps_consensus(self):
        store, manager = self.manager()
        manager.probe_once()
        manager.apply_effective_policy(True, True)
        self.assertEqual(store.probes, 0)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))

    def test_mount_recovery_requires_fresh_io_evidence(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (False, False))
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (True, True))
        manager._on_mount_state(False)
        self.assertEqual(store.policies[-1], (False, False))
        count = store.probes
        manager.probe_once()
        self.assertEqual(store.probes, count)
        manager._on_mount_state(True)
        manager.apply_effective_policy(True, True)
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (False, False))
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (True, True))

    def test_failed_close_retried_without_another_state_transition(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        store.fail_close = True
        with self.assertLogs(health.logger, level="WARNING"):
            manager._on_mount_state(False)
        self.assertEqual(store.policies[-1], (True, True))
        self.assertEqual(manager.local_policy(), (False, False))
        manager._on_mount_state(False)
        self.assertEqual(store.policies[-1], (False, False))

    def test_dfs_only_warmup_waits_for_mount_before_native_probes(self):
        store, manager = self.manager(deferred=True)
        probes_at_poll = []

        def fetch():
            probes_at_poll.append(store.probes)
            return len(probes_at_poll) > 1

        with (
            patch.object(manager._mount_subscriber, "_fetch", side_effect=fetch),
            patch.object(health.time, "sleep"),
            manager.dfs_only_warmup_policy(2),
        ):
            self.assertEqual(probes_at_poll, [0, 0, 2])
            self.assertEqual(store.policies[-1], (True, True))
        self.assertEqual(store.policies[-1], (False, False))

    def test_late_probe_result_cannot_reopen_after_unmount_and_remount(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        store.read_release = threading.Event()
        runner = threading.Thread(target=manager.probe_once)
        runner.start()
        self.assertTrue(store.read_entered.wait(1))
        manager._on_mount_state(False)
        manager._on_mount_state(True)
        store.read_release.set()
        runner.join(2)
        self.assertFalse(runner.is_alive())
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(manager.snapshot().read_successes, 0)


class GlobalServiceTest(unittest.TestCase):
    def test_spawned_schedulers_keep_their_own_private_endpoint(self):
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Event()
        queue = ctx.Queue()
        self.addCleanup(queue.close)
        ranks = []
        # Keep OS variables required by Windows' spawned Python/socket runtime.
        with (
            patch.dict(os.environ, POSIX_DFS_ENV),
            mount.mount_service_environment(None),
        ):
            with patch.object(
                mount,
                "check_mount_once",
                return_value=mount.MountCheckResult(mount.PRESENT, "test"),
            ):
                for _ in range(2):
                    service = mount.start_mount_service(_launcher_args())
                    self.addCleanup(service.close)
                    with mount.mount_service_environment(service):
                        rank = ctx.Process(
                            target=_rank_fetch_inherited,
                            args=(service.endpoint, ready, queue),
                        )
                        rank.start()
                    ranks.append(rank)
                    self.assertIsNone(mount.inherited_mount_endpoint())
                ready.set()
                results = [queue.get(timeout=15) for _ in ranks]
                for rank in ranks:
                    rank.join(5)
                    self.assertEqual(rank.exitcode, 0)
                self.assertEqual(results, [(True, True), (True, True)])

    def test_launch_environment_restores_previous_endpoint_on_failure(self):
        with patch.dict(os.environ, {}, clear=True):
            with mount.mount_service_environment(SimpleNamespace(endpoint="previous")):
                with self.assertRaisesRegex(RuntimeError, "launch failed"):
                    with mount.mount_service_environment(
                        SimpleNamespace(endpoint="new")
                    ):
                        self.assertEqual(mount.inherited_mount_endpoint(), "new")
                        raise RuntimeError("launch failed")
                self.assertEqual(mount.inherited_mount_endpoint(), "previous")
                with mount.mount_service_environment(None):
                    self.assertIsNone(mount.inherited_mount_endpoint())
                self.assertEqual(mount.inherited_mount_endpoint(), "previous")
            self.assertIsNone(mount.inherited_mount_endpoint())

    def test_inherited_environment_without_mooncake_storage_creates_no_service(self):
        cases = [
            _launcher_args(hicache_storage_backend=None),
            _launcher_args(hicache_storage_backend="file"),
            _launcher_args(enable_hierarchical_cache=False),
            _launcher_args(
                hicache_storage_backend=None,
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=True,
                unified_cache_external_linker_backend="mori",
            ),
        ]
        with patch.dict(os.environ, POSIX_DFS_ENV, clear=True):
            with patch.object(mount, "MountHealthService") as factory:
                for args in cases:
                    with self.subTest(args=args):
                        self.assertIsNone(mount.start_mount_service(args))
                factory.assert_not_called()

    def test_storage_paths_start_one_service_per_launcher_on_multiple_nodes(self):
        cases = [
            _launcher_args(),
            _launcher_args(
                enable_hierarchical_cache=False,
                disaggregation_decode_enable_offload_kvcache=True,
            ),
            _launcher_args(
                hicache_storage_backend=None,
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=True,
            ),
        ]
        with patch.dict(os.environ, POSIX_DFS_ENV, clear=True):
            for args in cases:
                with self.subTest(args=args):
                    first = mount.start_mount_service(args)
                    self.addCleanup(first.close)
                    second = mount.start_mount_service(args)
                    self.addCleanup(second.close)
                    self.assertNotEqual(first.endpoint, second.endpoint)
                    self.assertTrue(first._thread.is_alive())
                    self.assertTrue(second._thread.is_alive())

    def test_ray_never_publishes_a_launcher_loopback_service(self):
        with patch.dict(os.environ, POSIX_DFS_ENV, clear=True):
            with patch.object(mount, "MountHealthService") as factory:
                with self.assertLogs(mount.logger, level="WARNING") as logs:
                    self.assertIsNone(
                        mount.start_mount_service(_launcher_args(use_ray=True))
                    )
                factory.assert_not_called()
                self.assertIn("Ray", " ".join(logs.output))

    def test_initial_subscription_failure_closes_dfs_and_retries(self):
        for failure in (ConnectionRefusedError("not ready"), ValueError("mount view")):
            with self.subTest(failure=failure):
                recovered = threading.Event()
                states = []

                def on_state(present):
                    states.append(present)
                    if present:
                        recovered.set()

                subscriber = mount.MountHealthSubscriber(
                    '[12345, "test"]',
                    "/dfs/path",
                    dict(CONFIG, probe_interval_s=1),
                    on_state,
                )
                self.addCleanup(subscriber.close)
                with patch.object(
                    subscriber, "_fetch", side_effect=[failure, True, True]
                ):
                    with self.assertLogs(mount.logger, level="WARNING"):
                        subscriber.start()
                    self.assertTrue(recovered.wait(2))
                    subscriber.close()
                # Failed registration is not an explicit mount-loss report.
                self.assertEqual(states, [True])

    def test_two_spawned_ranks_share_one_immediate_inspection(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ) as check:
            service.start()
            service.start()
            ctx = multiprocessing.get_context("spawn")
            queue = ctx.Queue()
            self.addCleanup(queue.close)
            ranks = [
                ctx.Process(target=_rank_fetch, args=(service.endpoint, queue))
                for _ in range(2)
            ]
            for rank in ranks:
                rank.start()
            results = [queue.get(timeout=10) for _ in ranks]
            for rank in ranks:
                rank.join(5)
                self.assertEqual(rank.exitcode, 0)
            self.assertTrue(all(present for _, present, _ in results))
            self.assertTrue(
                all("mooncake-dfs-mount-check" not in names for _, _, names in results)
            )
            self.assertEqual(check.call_count, 1)

    def test_subscriber_close_does_not_stop_service_and_owner_loss_fails_closed(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ):
            service.start()
            states = []
            closed = threading.Event()

            def on_state(present):
                states.append(present)
                if not present:
                    closed.set()

            subscriber = mount.MountHealthSubscriber(
                service.endpoint,
                "/dfs/path",
                dict(CONFIG, probe_interval_s=1, failure_threshold=1),
                on_state,
                on_ipc_state=lambda available: closed.set() if not available else None,
            )
            self.addCleanup(subscriber.close)
            subscriber.start()
            other = mount.MountHealthSubscriber(
                service.endpoint,
                "/dfs/path",
                dict(CONFIG, probe_interval_s=1, failure_threshold=1),
                lambda _: None,
            )
            other.start()
            other.close()
            self.assertTrue(subscriber._fetch())
            service.close()
            self.assertTrue(closed.wait(5))
            self.assertEqual(states[0], True)
            self.assertTrue(all(states))

    def test_configuration_mismatch_is_reported(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ):
            service.start()
            one = mount.MountHealthSubscriber(
                service.endpoint, "/dfs/path", CONFIG, lambda _: None
            )
            self.assertTrue(one._fetch())
            two = mount.MountHealthSubscriber(
                service.endpoint, "/other/path", CONFIG, lambda _: None
            )
            with self.assertRaisesRegex(ValueError, "share a root"):
                two._fetch()

    def test_disabled_launcher_never_creates_service(self):
        with patch.dict(
            os.environ,
            {
                "MOONCAKE_DFS_FS_ADAPTER": "posix",
                "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "distributed_storage_backend",
            },
        ):
            with patch.object(mount, "MountHealthService") as factory:
                self.assertIsNone(
                    mount.start_mount_service(
                        _launcher_args(disable_mooncake_dfs_mount_check=True)
                    )
                )
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
