import ctypes
import errno
import os
import unittest
from unittest.mock import Mock, patch

from sglang.srt.utils import host_shared_memory as shm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEngramNUMA(unittest.TestCase):
    def _policy(self, error):
        lib = Mock()
        lib.numa_max_possible_node.return_value = 0

        def query(mode, mask, *args):
            mask[0] = 1
            ctypes.set_errno(error)
            return -1 if error else 0

        lib.get_mempolicy.side_effect = query
        lib.set_mempolicy.return_value = 0
        alloc = shm._HcuSharedAllocation.__new__(shm._HcuSharedAllocation)
        alloc.nbytes = alloc.span = 4096
        alloc.rank = 0
        alloc.base = ctypes.c_void_p()
        alloc.handle = shm._HsaIpcHandle()
        hip, hsa = Mock(), Mock()
        hip.hipHostMalloc.return_value = 0
        hsa.hsa_amd_ipc_memory_create.return_value = 0
        hip.hipHostGetDevicePointer.return_value = 0
        saved = ctypes.get_errno()
        self.addCleanup(ctypes.set_errno, saved)
        with (
            patch.dict(os.environ, HSA_USERPTR_FOR_PAGED_MEM="0"),
            patch("sglang.srt.utils.numa_utils.get_libnuma", return_value=lib),
            patch.object(shm, "_hcu_runtime", return_value=(hip, hsa)),
        ):
            alloc.nodes = alloc._prepare()
            alloc._allocate()
        hsa.hsa_amd_ipc_memory_create.assert_called_once()
        return alloc, lib

    def test_permission_denial_only_disables_explicit_placement(self):
        for code in (errno.EPERM, errno.EACCES):
            with self.subTest(code=code):
                alloc, lib = self._policy(code)
                self.assertEqual(alloc.nodes, [])
                self.assertEqual(alloc.hip.hipHostMalloc.call_args.args[-1], 0)
                lib.set_mempolicy.assert_not_called()

    def test_policy_is_restored_when_available(self):
        alloc, lib = self._policy(0)
        self.assertEqual(alloc.nodes, [0])
        self.assertEqual(
            alloc.hip.hipHostMalloc.call_args.args[-1], shm._HIP_HOST_MALLOC_NUMA_USER
        )
        self.assertEqual(lib.set_mempolicy.call_count, 2)

    def test_unexpected_query_failure_is_not_suppressed(self):
        with self.assertRaises(OSError) as caught:
            self._policy(errno.EINVAL)
        self.assertEqual(caught.exception.errno, errno.EINVAL)


if __name__ == "__main__":
    unittest.main()
