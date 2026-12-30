"""Ultra-light system & LLM telemetry collector (ctypes RAM/CPU, nvidia-smi GPU/VRAM, llama-server Qwen slots, live paid quotas, SQLite usage)."""
from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import queue
import re
import shutil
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
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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


def _format_reset_in(reset_epoch: float | None, now_epoch: float) -> str:
    if reset_epoch is None:
        return ""
    delta = int(reset_epoch - now_epoch)
    if delta <= 0:
        return "Reset (full)"
    days, rem = divmod(delta, 86400)
    hours, rem = divmod(rem, 3600)
    mins = max(1, rem // 60)
    if days > 0:
        return f"resets in {days}d {hours}h"
    if hours > 0:
        return f"resets in {hours}h {mins}m"
    return f"resets in {mins}m"


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _build_window_quota(
    *,
    remaining_percent: float,
    reset_epoch: float | None,
    now_epoch: float,
    reset_iso: str = "",
) -> dict[str, Any]:
    window_reset = reset_epoch is not None and now_epoch >= reset_epoch
    rem = 100.0 if window_reset else round(max(0.0, min(100.0, remaining_percent)), 1)
    iso = reset_iso
    if not iso and reset_epoch is not None:
        iso = dt.datetime.fromtimestamp(reset_epoch, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "remaining_percent": rem,
        "used_percent": round(max(0.0, min(100.0, 100.0 - rem)), 1),
        "resets_at": iso,
        "resets_in": _format_reset_in(reset_epoch, now_epoch),
        "window_reset": window_reset,
    }


def _read_codex_quota(sessions_dir: Path | None = None, now_epoch: float | None = None) -> dict[str, Any]:
    """Read Codex 5-hour & weekly rolling rate_limits from the newest local Codex rollout session."""
    now_ts = time.time() if now_epoch is None else now_epoch
    base_dir = sessions_dir if sessions_dir is not None else (Path.home() / ".codex" / "sessions")
    if not base_dir.is_dir():
        return {"available": False, "source": "codex-session", "error": "No local Codex sessions found"}

    try:
        files = sorted(base_dir.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
    except OSError as exc:
        return {"available": False, "source": "codex-session", "error": str(exc)}

    newest: dict[str, Any] | None = None
    newest_ts = float('-inf')
    for fpath in files:
        try:
            # Read tail chunks first (rollout files can be multi-MB; latest rate_limits is near EOF)
            size = fpath.stat().st_size
            read_bytes = min(size, 512 * 1024)
            with fpath.open("rb") as fh:
                if size > read_bytes:
                    fh.seek(size - read_bytes)
                chunk = fh.read().decode("utf-8", errors="ignore")
            lines = chunk.splitlines()
            for raw in reversed(lines):
                if '"rate_limits"' not in raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                payload = ev.get("payload") if isinstance(ev, dict) else None
                rl = payload.get("rate_limits") if isinstance(payload, dict) else None
                if not isinstance(rl, dict):
                    continue
                five_hour = None
                weekly = None
                for key in ("primary", "secondary"):
                    bucket = rl.get(key)
                    if not isinstance(bucket, dict) or bucket.get("used_percent") is None:
                        continue
                    win_min = int(bucket.get("window_minutes") or 0)
                    rem_pct = 100.0 - float(bucket["used_percent"])
                    rst = float(bucket["resets_at"]) if bucket.get("resets_at") is not None else None
                    entry = _build_window_quota(remaining_percent=rem_pct, reset_epoch=rst, now_epoch=now_ts)
                    if win_min <= 360 or (key == "primary" and five_hour is None):
                        five_hour = entry
                    else:
                        weekly = entry
                if five_hour or weekly:
                    candidate = {
                        "available": True,
                        "source": "codex-session",
                        "plan_type": str(rl.get("plan_type") or "subscription").title(),
                        "as_of": str(ev.get("timestamp") or ""),
                        "five_hour": five_hour,
                        "weekly": weekly,
                    }
                    timestamp = _parse_iso_epoch(candidate["as_of"])
                    if timestamp is not None and timestamp > newest_ts:
                        newest, newest_ts = candidate, timestamp
                    break
        except OSError:
            continue

    return newest or {"available": False, "source": "codex-session", "error": "No Codex rate-limit snapshot found yet"}


def _parse_codex_live_quota(result: dict[str, Any], now_epoch: float | None = None) -> dict[str, Any]:
    now = time.time() if now_epoch is None else now_epoch
    limits = result.get('rateLimits') or {}
    five_hour = weekly = None
    for bucket in (limits.get('primary'), limits.get('secondary')):
        if not isinstance(bucket, dict) or bucket.get('usedPercent') is None or bucket.get('resetsAt') is None:
            continue
        minutes = int(bucket.get('windowDurationMins') or 0)
        window = _build_window_quota(remaining_percent=100 - float(bucket['usedPercent']),
                                     reset_epoch=float(bucket['resetsAt']), now_epoch=now)
        if minutes == 300:
            five_hour = window
        elif minutes > 360:
            weekly = window
    if not five_hour:
        return {'available': False, 'source': 'codex-app-server', 'error': 'No five-hour rate limit returned'}
    return {'available': True, 'source': 'codex-app-server', 'plan_type': str(limits.get('planType') or 'subscription').title(),
            'as_of': dt.datetime.fromtimestamp(now, tz=dt.timezone.utc).isoformat().replace('+00:00', 'Z'),
            'five_hour': five_hour, 'weekly': weekly}


def _read_codex_quota_live(timeout_s: float = 8.0) -> dict[str, Any]:
    """Read account rate limits through Codex app-server; never starts an inference turn."""
    cmd = shutil.which('codex.cmd') or shutil.which('codex')
    if not cmd:
        return {'available': False, 'source': 'codex-app-server', 'error': 'Codex CLI unavailable'}
    proc = None
    try:
        proc = subprocess.Popen([cmd, 'app-server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
                                creationflags=_CREATE_NO_WINDOW)
        messages: queue.Queue = queue.Queue()
        def read() -> None:
            try:
                for line in proc.stdout:
                    try:
                        messages.put(json.loads(line))
                    except ValueError:
                        continue
            finally:
                messages.put(None)
        threading.Thread(target=read, daemon=True, name='critter-codex-quota-reader').start()
        def send(value: dict[str, Any]) -> None:
            proc.stdin.write(json.dumps(value) + '\n')
            proc.stdin.flush()
        send({'id': 1, 'method': 'initialize', 'params': {'clientInfo': {'name': 'critter_hq', 'title': 'CritterHQ', 'version': '1.0'}}})
        deadline = time.monotonic() + timeout_s
        initialized = False
        while time.monotonic() < deadline:
            try:
                msg = messages.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if msg is None:
                break
            if not isinstance(msg, dict):
                continue
            if msg.get('id') == 1 and not initialized:
                if msg.get('error'):
                    break
                initialized = True
                send({'method': 'initialized', 'params': {}})
                send({'id': 2, 'method': 'account/rateLimits/read'})
            elif msg.get('id') == 2:
                if isinstance(msg.get('result'), dict):
                    return _parse_codex_live_quota(msg['result'])
                break
    except (OSError, ValueError, TypeError, BrokenPipeError):
        pass
    finally:
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                if os.name == 'nt':
                    try:
                        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                                       capture_output=True, timeout=3, creationflags=_CREATE_NO_WINDOW)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                try: proc.kill()
                except OSError: pass
    return {'available': False, 'source': 'codex-app-server', 'error': 'Live quota unavailable'}


def _parse_agy_group_quota(groups: list[Any], match_substr: str, default_label: str, now_ts: float) -> dict[str, Any]:
    target_group = None
    for g in groups:
        if isinstance(g, dict) and match_substr in str(g.get("name") or "").lower():
            target_group = g
            break
    if target_group is None and match_substr == "gemini" and groups and isinstance(groups[0], dict):
        target_group = groups[0]
    if not target_group:
        return {"available": False, "source": "agy-usage", "error": f"No {default_label} quota group returned by agy usage"}

    five_hour = None
    weekly = None
    for b in target_group.get("buckets") or []:
        if not isinstance(b, dict) or b.get("remaining_fraction") is None:
            continue
        rem_pct = float(b["remaining_fraction"]) * 100.0
        reset_iso = str(b.get("reset_time") or "")
        reset_epoch = _parse_iso_epoch(reset_iso)
        entry = _build_window_quota(
            remaining_percent=rem_pct, reset_epoch=reset_epoch, now_epoch=now_ts, reset_iso=reset_iso
        )
        win = str(b.get("window") or "").lower()
        bid = str(b.get("id") or "").lower()
        if win == "5h" or "5h" in bid:
            five_hour = entry
        elif win == "weekly" or "week" in bid:
            weekly = entry

    if not five_hour and not weekly:
        return {"available": False, "source": "agy-usage", "error": "No 5h/weekly buckets found"}

    return {
        "available": True,
        "source": "agy-usage",
        "plan_type": str(target_group.get("name") or default_label),
        "as_of": dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "five_hour": five_hour,
        "weekly": weekly,
    }


def _parse_agy_usage_json(raw_text: str, now_epoch: float | None = None, *, group_key: str = "gemini") -> dict[str, Any]:
    """Parse `agy usage --json` output into normalized 5-hour & weekly remaining quota objects."""
    now_ts = time.time() if now_epoch is None else now_epoch
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return {"available": False, "source": "agy-usage", "error": f"Invalid agy usage JSON: {exc}"}

    groups = (((doc.get("command") or {}).get("data") or {}).get("groups")) or []
    if group_key == "both":
        return {
            "gemini": _parse_agy_group_quota(groups, "gemini", "Gemini", now_ts),
            "claude": _parse_agy_group_quota(groups, "claude", "Claude", now_ts),
        }
    return _parse_agy_group_quota(groups, group_key, group_key.title(), now_ts)


def _read_agy_quotas(agy_exe: str | None = None, now_epoch: float | None = None) -> dict[str, dict[str, Any]]:
    """Query `agy usage --json` once for BOTH Gemini AND Claude 5-hour & weekly subscription quotas."""
    exe = agy_exe or shutil.which("agy.exe") or shutil.which("agy")
    if not exe:
        fallback = Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin" / "agy.exe"
        if fallback.is_file():
            exe = str(fallback)
    if not exe:
        err = {"available": False, "source": "agy-usage", "error": "agy CLI not found"}
        return {"gemini": err, "claude": dict(err)}
    try:
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 20.0, "encoding": "utf-8", "errors": "replace"}
        if sys.platform == "win32":
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        proc = subprocess.run([exe, "usage", "--json"], **kwargs)
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:160]
            err = {"available": False, "source": "agy-usage", "error": err_msg}
            return {"gemini": err, "claude": dict(err)}
        return _parse_agy_usage_json(proc.stdout.strip(), now_epoch=now_epoch, group_key="both")
    except Exception as exc:
        err = {"available": False, "source": "agy-usage", "error": str(exc)[:160]}
        return {"gemini": err, "claude": dict(err)}


def _read_gemini_quota(agy_exe: str | None = None, now_epoch: float | None = None) -> dict[str, Any]:
    """Query `agy usage --json` for live Gemini 5-hour & weekly remaining subscription quotas."""
    return _read_agy_quotas(agy_exe=agy_exe, now_epoch=now_epoch)["gemini"]


class TelemetryCollector:
    """Zero-bloat cached hardware + Qwen context + live subscription quota + SQLite usage collector."""

    def __init__(self, store: CritterStore, cache_ttl_s: float = 2.5, quota_ttl_s: float = 45.0) -> None:
        self.store = store
        self.cache_ttl_s = cache_ttl_s
        self.quota_ttl_s = quota_ttl_s
        self._lock = threading.Lock()
        self._last_cpu_times: tuple[int, int, int] | None = None
        self._cached_hw: tuple[float, dict[str, Any]] | None = None
        self._cached_codex_quota: tuple[float, dict[str, Any]] | None = None
        self._live_guard_quota: tuple[float, dict[str, Any]] | None = None
        self._live_guard_refreshing = False
        self._last_guard_refresh = 0.0
        self._cached_gemini_quota: tuple[float, dict[str, Any]] | None = None
        self._gemini_refreshing = False
        self._last_gemini_refresh = 0.0

    def get_codex_guard_quota(self) -> dict[str, Any]:
        """Return newest observed quota while refreshing live data in the background."""
        now = time.monotonic()
        with self._lock:
            if not self._live_guard_refreshing and now - self._last_guard_refresh >= 20:
                self._live_guard_refreshing = True
                self._last_guard_refresh = now
                def refresh() -> None:
                    try:
                        value = _read_codex_quota_live()
                        if value.get('available'):
                            with self._lock:
                                self._live_guard_quota = (time.monotonic(), value)
                    finally:
                        with self._lock:
                            self._live_guard_refreshing = False
                threading.Thread(target=refresh, daemon=True, name='critter-codex-quota-refresh').start()
            live = self._live_guard_quota[1] if self._live_guard_quota else {}
        local = _read_codex_quota()
        if not live:
            return local
        if not local.get('available'):
            return live
        return max((local, live), key=lambda value: _parse_iso_epoch(value.get('as_of')) or 0)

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

    def _refresh_gemini_quota_async(self) -> None:
        def _worker() -> None:
            try:
                data = _read_agy_quotas()
                has_available = any(isinstance(v, dict) and v.get("available") for v in data.values())
                with self._lock:
                    if has_available or self._cached_gemini_quota is None:
                        self._cached_gemini_quota = (time.monotonic(), data)
            finally:
                with self._lock:
                    self._gemini_refreshing = False

        with self._lock:
            if self._gemini_refreshing:
                return
            self._gemini_refreshing = True
            self._last_gemini_refresh = time.monotonic()
        threading.Thread(target=_worker, daemon=True, name="critter-agy-quota").start()

    def _get_subscription_quotas(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            codex_entry = self._cached_codex_quota
            gemini_entry = self._cached_gemini_quota
            gemini_busy = self._gemini_refreshing
            last_gemini_refresh = self._last_gemini_refresh

        if force_refresh or not codex_entry or (now - codex_entry[0]) >= self.quota_ttl_s:
            codex = _read_codex_quota()
            with self._lock:
                self._cached_codex_quota = (now, codex)
        else:
            codex = codex_entry[1]

        gemini_stale = force_refresh or not gemini_entry or (now - last_gemini_refresh) >= self.quota_ttl_s
        if gemini_stale and not gemini_busy:
            self._refresh_gemini_quota_async()

        if gemini_entry:
            agy_map = gemini_entry[1]
            gemini = agy_map["gemini"] if "gemini" in agy_map else agy_map
            claude = agy_map["claude"] if "claude" in agy_map else {"available": False, "loading": True, "source": "agy-usage"}
        else:
            gemini = {"available": False, "loading": True, "source": "agy-usage", "error": "Fetching live Gemini quota..."}
            claude = {"available": False, "loading": True, "source": "agy-usage", "error": "Fetching live Claude quota..."}

        return {"codex": codex, "gemini": gemini, "claude": claude}

    def get_quota_snapshot(self) -> dict[str, Any]:
        """Lightweight cached paid-subscription quota snapshot (zero CPU/GPU polling)."""
        return self._get_subscription_quotas(force_refresh=False)

    def snapshot(self, office_id: str | None = None, *, force_quota_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force_quota_refresh and self._cached_hw and (now - self._cached_hw[0]) < self.cache_ttl_s:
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
        quotas = self._get_subscription_quotas(force_refresh=force_quota_refresh)
        return {
            "ok": True,
            **hw,
            "usage": usage,
            "subscription_quotas": quotas,
        }
