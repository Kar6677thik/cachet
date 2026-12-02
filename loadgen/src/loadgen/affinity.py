"""Pin processes to CPU sets so the load generator and router stay off the replicas' cores.

Windows uses ``SetProcessAffinityMask``; Linux uses ``os.sched_setaffinity``. A mask of None
means "leave as is". Failures raise: an unpinned benchmark is not the benchmark we meant to run.
"""

import os
import sys


def mask_to_cpus(mask: int) -> set[int]:
    """Logical CPU indices set in ``mask``."""
    return {i for i in range(mask.bit_length()) if mask >> i & 1}


def pin(pid: int, mask: int | None) -> None:
    """Restrict process ``pid`` (0 = this process) to the CPUs in ``mask``."""
    if mask is None:
        return
    if mask <= 0:
        msg = f"affinity mask must be positive, got {mask:#x}"
        raise ValueError(msg)
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        process_set_information, process_query_information = 0x0200, 0x0400
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        access = process_set_information | process_query_information
        handle = kernel32.GetCurrentProcess() if pid == 0 else kernel32.OpenProcess(access, 0, pid)
        if not handle or not kernel32.SetProcessAffinityMask(handle, mask):
            msg = f"SetProcessAffinityMask({pid}, {mask:#x}) failed: {ctypes.get_last_error()}"
            raise OSError(msg)
        if pid != 0:
            kernel32.CloseHandle(handle)
    else:
        os.sched_setaffinity(pid, mask_to_cpus(mask))
