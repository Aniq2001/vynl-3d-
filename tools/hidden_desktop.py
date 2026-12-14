"""Run a command on a hidden Windows desktop, so windows it opens never show on the screen (GUI runs, timing runs).

    python tools/hidden_desktop.py [--timeout SECONDS] <command...>

The command's stdout and stderr go to a log file (``HIDDEN_DESKTOP_LOG``, else a new file in the temp folder), which
the command line prints when the command ends. A command still running at the timeout is ended, with the processes it
started (they are kept in a job of their own); nothing else is touched. ``python`` as the command means this Python.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import uuid
from ctypes import wintypes
from pathlib import Path

PREFIX = "postterra_hidden"  # every desktop made here starts with this
TIMED_OUT = 124


class _StartupInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD)]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def current_desktop() -> str:
    """The name of the desktop this thread is on ("Default" is the one on the screen)."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetThreadDesktop.restype = wintypes.HANDLE
    user32.GetUserObjectInformationW.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                 ctypes.POINTER(wintypes.DWORD)]
    name = ctypes.create_unicode_buffer(256)
    needed = wintypes.DWORD()
    desk = user32.GetThreadDesktop(kernel32.GetCurrentThreadId())
    if not user32.GetUserObjectInformationW(desk, 2, name, ctypes.sizeof(name), ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    return name.value


def run(args: list[str], timeout_s: float = 900, env: dict | None = None, log: str | os.PathLike | None = None) -> int:
    """Run *args* on a new hidden desktop and wait; returns its exit code (:data:`TIMED_OUT` when it was ended).
    *env* replaces the environment; *log* takes stdout and stderr."""
    import msvcrt

    args = [str(a) for a in args]
    if args and args[0].lower() in ("python", "python.exe"):
        args[0] = sys.executable
    env = dict(os.environ if env is None else env)
    env.pop("QT_QPA_PLATFORM", None)  # a real window (hidden), not Qt's offscreen one
    env.setdefault("PYTHONUTF8", "1")
    log = Path(log or env.get("HIDDEN_DESKTOP_LOG")
               or Path(tempfile.gettempdir()) / f"{PREFIX}_{uuid.uuid4().hex[:8]}.log")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.CreateDesktopW.restype = wintypes.HANDLE
    user32.CreateDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p, wintypes.DWORD,
                                      wintypes.DWORD, ctypes.c_void_p]
    user32.CloseDesktop.argtypes = [wintypes.HANDLE]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                        wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                                        ctypes.POINTER(_StartupInfo), ctypes.POINTER(_ProcessInfo)]
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    name = f"{PREFIX}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    desktop = user32.CreateDesktopW(name, None, None, 0, 0x10000000, None)  # GENERIC_ALL
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    job = None
    pi = _ProcessInfo()
    try:
        job = kernel32.CreateJobObjectW(None, None)
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE: nothing of ours is left behind
        kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as out, open(os.devnull, "rb") as nul:
            handles = [msvcrt.get_osfhandle(nul.fileno()), msvcrt.get_osfhandle(out.fileno())]
            for h in handles:
                os.set_handle_inheritable(h, True)
            si = _StartupInfo()
            si.cb = ctypes.sizeof(si)
            si.lpDesktop = name
            si.dwFlags = 0x100  # STARTF_USESTDHANDLES
            si.hStdInput, si.hStdOutput, si.hStdError = handles[0], handles[1], handles[1]
            line = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
            block = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in sorted(env.items(),
                                                                                         key=lambda i: i[0].upper())))
            flags = 0x4 | 0x400  # CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT
            if not kernel32.CreateProcessW(None, line, None, None, True, flags, block, None, ctypes.byref(si),
                                           ctypes.byref(pi)):
                raise ctypes.WinError(ctypes.get_last_error())
        in_job = kernel32.AssignProcessToJobObject(job, pi.hProcess)
        kernel32.ResumeThread(pi.hThread)
        end = time.monotonic() + timeout_s
        while kernel32.WaitForSingleObject(pi.hProcess, 200) == 0x102:  # WAIT_TIMEOUT: Ctrl+C still gets through
            if time.monotonic() > end:
                kernel32.TerminateJobObject(job, TIMED_OUT) if in_job else kernel32.TerminateProcess(pi.hProcess,
                                                                                                    TIMED_OUT)
                kernel32.WaitForSingleObject(pi.hProcess, 10_000)
                return TIMED_OUT
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
        return code.value
    finally:
        for h in (pi.hThread, pi.hProcess, job):
            if h:
                kernel32.CloseHandle(h)
        user32.CloseDesktop(desktop)


def main(argv: list[str]) -> int:
    timeout_s = 900.0
    if argv[:1] == ["--timeout"]:
        timeout_s, argv = float(argv[1]), argv[2:]
    if not argv:
        print(__doc__)
        return 2
    log = os.environ.get("HIDDEN_DESKTOP_LOG") or str(Path(tempfile.gettempdir())
                                                      / f"{PREFIX}_{uuid.uuid4().hex[:8]}.log")
    code = run(argv, timeout_s, log=log)
    sys.stdout.write(Path(log).read_text(encoding="utf-8", errors="replace"))
    print(f"[exit {code}; log {log}]")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
