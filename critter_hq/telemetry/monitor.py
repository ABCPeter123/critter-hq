"""Ultra-light system & LLM telemetry collector (ctypes RAM/CPU, nvidia-smi GPU/VRAM, llama-server Qwen slots, SQLite usage)."""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from critter_hq.core.policy import DEFAULT_QWEN_BASE_URL
from critter_hq.store.db import CritterStore

SANDBOX_LAUNCHER = Path(r"E:\workspace\orca-qwen-sandbox\start_shared_qwen.py")


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _resolve_qwen_key() -> str:
    for var in ("QWEN_LOCAL_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if SANDBOX_LAUNCHER.is_file():
        text = SANDBOX_LAUNCHER.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'^\s*API_KEY\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
        if m:
            return m.group(1)
    return "local-agent"


class TelemetryCollector:
    """Zero-bloat cached hardware + Qwen context + agent credit telemetry collector."""

    def __init__(self, store: CritterStore, cache_ttl_s: float = 2.5) -> None:
        self.store = store
        self.cache_ttl_s = cache_ttl_s
        self._lock = threading.Lock()
        self._last_cpu_times: tuple[int, int, int] | None = None
        self._cached_hw: tuple[float, dict[str, Any]] | None = None

    def _read_ram(self) -> dict[str, Any]:
        if sys.platform == "win32":
            try:
                st = _MEMORYSTATUSEX()
                st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
                total_gb = st.ullTotalPhys / (1024 ** 3)
                used_gb = (st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3)
                return {
                    "used_gb": round(used_gb, 2),
                    "total_gb": round(total_gb, 2),
                    "percent": int(st.dwMemoryLoad),
                }
            except Exception:
                pass
        else:
            try:
                info: dict[str, int] = {}
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
                total = info.get("MemTotal", 0)
                avail = info.get("MemAvailable", info.get("MemFree", 0))
                if total > 0:
                    used = total - avail
                    return {
                        "used_gb": round(used / (1024 ** 2), 2),
                        "total_gb": round(total / (1024 ** 2), 2),
                        "percent": round((used / total) * 100),
                    }
            except Exception:
                pass
        return {"used_gb": 0.0, "total_gb": 0.0, "percent": 0}

    def _read_cpu_percent(self) -> float:
        if sys.platform == "win32":
            try:
                idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
                ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
                cur = (_ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user))
                prev = self._last_cpu_times
                self._last_cpu_times = cur
                if prev is None:
                    time.sleep(0.05)
                    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
                    prev = cur
                    cur = (_ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user))
                    self._last_cpu_times = cur
                d_idle = cur[0] - prev[0]
                d_total = (cur[1] - prev[1]) + (cur[2] - prev[2])
                if d_total > 0:
                    return round(max(0.0, min(100.0, (1.0 - (d_idle / d_total)) * 100.0)), 1)
            except Exception:
                pass
        else:
            try:
                load1 = os.getloadavg()[0]
                cores = os.cpu_count() or 1
                return round(min(100.0, (load1 / cores) * 100.0), 1)
            except Exception:
                pass
        return 0.0

    def _read_cpu_temp(self) -> float | None:
        if sys.platform != "win32":
            for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
                try:
                    val = int(p.read_text(encoding="utf-8").strip())
                    if 1000 < val < 120000:
                        return round(val / 1000.0, 1)
                except Exception:
                    continue
        return None  # Windows hides ACPI CPU thermal zones from non-admin processes; reported honestly as null.

    def _read_gpu(self) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 5:
                    v_used = int(float(parts[3]))
                    v_tot = max(1, int(float(parts[4])))
                    return {
                        "available": True,
                        "name": parts[0],
                        "util_percent": int(float(parts[1])),
                        "temp_c": int(float(parts[2])),
                        "vram_used_mb": v_used,
                        "vram_total_mb": v_tot,
                        "vram_percent": round((v_used / v_tot) * 100, 1),
                    }
        except Exception:
            pass
        return {"available": False, "name": "No NVIDIA GPU detected", "util_percent": 0, "temp_c": None, "vram_used_mb": 0, "vram_total_mb": 0, "vram_percent": 0}

    def _read_qwen_slot(self) -> dict[str, Any]:
        base = (os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
        root = base[:-3] if base.endswith("/v1") else base
        headers = {"Authorization": f"Bearer {_resolve_qwen_key()}"}
        info: dict[str, Any] = {
            "reachable": False,
            "model_alias": "local-agent",
            "model_file": "",
            "n_ctx": 0,
            "prompt_tokens": 0,
            "context_percent": 0.0,
            "is_processing": False,
            "total_slots": 0,
        }
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{root}/slots", headers=headers), timeout=1.5) as r:
                slots = json.loads(r.read().decode("utf-8", errors="replace"))
                slot = slots[0] if isinstance(slots, list) and slots else (slots if isinstance(slots, dict) else {})
                n_ctx = int(slot.get("n_ctx") or 0)
                ptok = int(slot.get("n_prompt_tokens") or 0)
                info.update({
                    "reachable": True,
                    "n_ctx": n_ctx,
                    "prompt_tokens": ptok,
                    "context_percent": round((ptok / n_ctx) * 100.0, 1) if n_ctx > 0 else 0.0,
                    "is_processing": bool(slot.get("is_processing", False)),
                    "total_slots": len(slots) if isinstance(slots, list) else 1,
                })
        except Exception:
            return info

        try:
            with urllib.request.urlopen(urllib.request.Request(f"{root}/props", headers=headers), timeout=1.5) as r:
                props = json.loads(r.read().decode("utf-8", errors="replace"))
                info["model_alias"] = props.get("model_alias") or "local-agent"
                mpath = str(props.get("model_path") or "")
                info["model_file"] = Path(mpath).name if mpath else ""
                info["quant"] = props.get("model_ftype") or ""
        except Exception:
            pass
        return info

    def snapshot(self, office_id: str | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._cached_hw and (now - self._cached_hw[0]) < self.cache_ttl_s:
                hw = self._cached_hw[1]
            else:
                hw = {
                    "cpu": {"percent": self._read_cpu_percent(), "cores": os.cpu_count() or 1, "temp_c": self._read_cpu_temp()},
                    "ram": self._read_ram(),
                    "gpu": self._read_gpu(),
                    "qwen_server": self._read_qwen_slot(),
                }
                self._cached_hw = (now, hw)

        usage = self.store.get_usage_summary(office_id=office_id, window_hours=5)
        return {
            "ok": True,
            **hw,
            "usage": usage,
        }
