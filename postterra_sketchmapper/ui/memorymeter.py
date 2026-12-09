"""The memory display at the bottom left of the window: "Memory 12.5 / 15.7 GB" (the PC's memory in use, of all of it,
as Task Manager counts it), with what this app takes in its tooltip. Amber when memory runs short (85 %), red when
nearly full (95 %), so a big scan or model that would make the PC crawl is seen coming.

Qt's status bar hides its left-hand widgets while it shows a message, so the meter and the message share one strip
(install): the meter first, the message after it, both always shown. Read from Windows directly (no extra package);
psutil elsewhere when it is there, else the meter stays hidden.
"""
from __future__ import annotations

import sys

from PySide6 import QtCore, QtWidgets

GB = 1024 ** 3
HIGH, FULL = 0.85, 0.95  # amber from here, red from here
EVERY_MS = 2000
APP = "PostTerra SketchMapper"
COLOURS = {"high": "#d68910", "full": "#c0392b"}


# ---------------------------------------------------------------------------------------------- reading
def system_memory() -> tuple[int, int] | None:
    """(bytes in use, bytes in all) of the PC's memory, or None when it can't be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import c_ulong, c_ulonglong

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", c_ulong), ("dwMemoryLoad", c_ulong), ("ullTotalPhys", c_ulonglong),
                        ("ullAvailPhys", c_ulonglong), ("ullTotalPageFile", c_ulonglong),
                        ("ullAvailPageFile", c_ulonglong), ("ullTotalVirtual", c_ulonglong),
                        ("ullAvailVirtual", c_ulonglong), ("ullAvailExtendedVirtual", c_ulonglong)]

        st = MemoryStatus()
        st.dwLength = ctypes.sizeof(MemoryStatus)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) and st.ullTotalPhys:
                return int(st.ullTotalPhys - st.ullAvailPhys), int(st.ullTotalPhys)
        except (AttributeError, OSError):
            return None
        return None
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total - vm.available), int(vm.total)
    except Exception:
        return None


def app_memory() -> int | None:
    """Bytes of memory this app holds (its working set, near Task Manager's Memory column), or None."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import c_size_t, c_ulong, wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", c_ulong), ("PageFaultCount", c_ulong), ("PeakWorkingSetSize", c_size_t),
                        ("WorkingSetSize", c_size_t), ("QuotaPeakPagedPoolUsage", c_size_t),
                        ("QuotaPagedPoolUsage", c_size_t), ("QuotaPeakNonPagedPoolUsage", c_size_t),
                        ("QuotaNonPagedPoolUsage", c_size_t), ("PagefileUsage", c_size_t),
                        ("PeakPagefileUsage", c_size_t)]

        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), c_ulong]
            c = Counters()
            c.cb = ctypes.sizeof(Counters)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return int(c.WorkingSetSize)
        except (AttributeError, OSError):
            return None
        return None
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------- words
def memory_text(used: int, total: int) -> str:
    return f"Memory {used / GB:.1f} / {total / GB:.1f} GB"


def memory_level(used: int, total: int) -> str:
    share = used / total if total else 0.0
    return "full" if share >= FULL else "high" if share >= HIGH else "ok"


def memory_tip(used: int, total: int, app: int | None) -> str:
    lines = [f"This PC: {used / GB:.1f} GB of {total / GB:.1f} GB in use ({round(100 * used / total)} %)"]
    if app is not None:
        lines.append(f"{APP}: {app / GB:.1f} GB")
    level = memory_level(used, total)
    if level == "full":
        lines.append("Memory is nearly full: save your work, and close other programs you don't need.")
    elif level == "high":
        lines.append("Memory is running short: close other programs you don't need.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- the widgets
class MemoryMeter(QtWidgets.QLabel):
    """'Memory 12.5 / 15.7 GB', read again every two seconds."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("memoryMeter")
        self.setProperty("level", "ok")
        self._timer = QtCore.QTimer(self, interval=EVERY_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def refresh(self) -> None:
        reading = system_memory()
        if reading is None:
            self.hide()
            return
        used, total = reading
        level = memory_level(used, total)
        self.setText(memory_text(used, total))
        self.setToolTip(memory_tip(used, total, app_memory()))
        if level != self.property("level"):
            self.setProperty("level", level)
            self.setStyleSheet(f"color: {COLOURS[level]}; font-weight: 600;" if level in COLOURS else "")
        if self.isHidden() and self.parentWidget() is not None:
            self.show()


class StatusMessage(QtWidgets.QLabel):
    """The status bar's message, shown beside the meter (cut short with … when the window is narrow)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setObjectName("statusMessage")
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def show_message(self, text: str) -> None:
        self._full = text or ""
        self.setToolTip(self._full if len(self._full) > 60 else "")
        self._elide()

    def text_shown(self) -> str:
        return self._full

    def _elide(self) -> None:
        super().setText(self.fontMetrics().elidedText(self._full, QtCore.Qt.ElideRight, max(0, self.width())))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()


def install(win) -> MemoryMeter:
    """Put the meter at the bottom left of *win*'s status bar, its messages beside it (Qt's own message drawing
    gets no room: the strip is the first widget on the right-hand side and stretches over the whole row)."""
    bar = win.statusBar()
    strip = QtWidgets.QWidget(bar)
    strip.setObjectName("statusStrip")
    row = QtWidgets.QHBoxLayout(strip)
    row.setContentsMargins(4, 0, 0, 0)
    row.setSpacing(16)
    meter = MemoryMeter(strip)
    message = StatusMessage(strip)
    row.addWidget(meter)
    row.addWidget(message, 1)
    bar.insertPermanentWidget(0, strip, 1)
    bar.messageChanged.connect(message.show_message)
    message.show_message(bar.currentMessage())
    win.memory_meter, win.status_message = meter, message
    return meter
