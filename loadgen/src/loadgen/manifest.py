"""Hardware and software manifest written next to every result set (rules, section 7)."""

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import httpx

PACKAGES = ("cachet", "cachet-loadgen", "httpx", "numpy", "pyarrow", "fastapi", "uvicorn")
CMD_TIMEOUT_S = 10.0


def _run(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=CMD_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() or None


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        import winreg  # noqa: PLC0415 - Windows only

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _mem_total_kib() -> int | None:
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 - Windows only

        class MemoryStatus(ctypes.Structure):
            _fields_ = (
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong),
            )  # fmt: skip

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.total_phys // 1024)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    return None


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def _props(urls: list[str]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for url in urls:
        try:
            response = httpx.get(f"{url.rstrip('/')}/props", timeout=5.0)
            props[url] = (
                response.json() if response.is_success else {"status": response.status_code}
            )
        except (httpx.HTTPError, ValueError) as exc:
            props[url] = {"error": repr(exc)}
    return props


def collect(*, config: dict[str, Any], replica_urls: list[str], argv: list[str]) -> dict[str, Any]:
    """Everything needed to reproduce or question a result set."""
    windows_power = _run(["powercfg.exe", "/getactivescheme"])
    on_ac = _run(["powershell.exe", "-NoProfile", "-Command",
                  "(Get-CimInstance Win32_Battery).BatteryStatus"])  # fmt: skip
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "argv": argv,
        "git": {
            # a source export (no .git, e.g. on Kaggle) passes the commit in CACHET_COMMIT
            "head": _run(["git", "rev-parse", "HEAD"]) or os.environ.get("CACHET_COMMIT"),
            "dirty": bool(_run(["git", "status", "--porcelain"])),
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "mem_total_kib": _mem_total_kib(),
            "windows_power_scheme": windows_power,
            # Win32_Battery.BatteryStatus: 2 means on AC power
            "windows_battery_status": on_ac,
        },
        "python": sys.version,
        "packages": _versions(),
        "replicas": _props(replica_urls),
        "config": config,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Pretty JSON, stable key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
