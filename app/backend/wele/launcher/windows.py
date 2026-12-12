"""Windows details of the launcher: one instance per user, a hidden console for the children, and the
"Start with Windows" shortcut in the user's Startup folder."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("wele.launcher")

MUTEX_NAME = "Local\\WeLe-Launcher-single-instance"
ERROR_ALREADY_EXISTS = 183
SHORTCUT_NAME = "WeLe.lnk"


class SingleInstance:
    """A named mutex: the first launcher owns it; a second one sees ``ERROR_ALREADY_EXISTS`` and exits.
    Windows releases the mutex when the owning process ends, also after a crash."""

    def __init__(self, name: str = MUTEX_NAME) -> None:
        self.name = name
        self._handle: int | None = None

    def acquire(self) -> bool:
        if os.name != "nt":  # pragma: no cover - WeLe targets Windows
            return True
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel32.CreateMutexW(None, False, self.name)
        already = ctypes.get_last_error() == ERROR_ALREADY_EXISTS
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateMutexW failed")
        if already:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle is not None and os.name == "nt":
            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self._handle))
            self._handle = None


def ensure_hidden_console() -> None:
    """Started with ``pythonw`` (the tray app has no window), the launcher has no console. Its children (Python,
    qdrant.exe) would each open a console window, and Ctrl+Break could not reach them. So the launcher makes one
    console, hides it, and the children share it."""
    if os.name != "nt":  # pragma: no cover
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetConsoleWindow.restype = ctypes.c_void_p
    if kernel32.GetConsoleWindow():
        return
    if kernel32.AllocConsole():
        window = kernel32.GetConsoleWindow()
        if window:
            ctypes.WinDLL("user32").ShowWindow(ctypes.c_void_p(window), 0)  # SW_HIDE
    import signal

    # Ctrl+Break goes to the children's process groups only; the launcher ignores console events.
    for name in ("SIGINT", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, signal.SIG_IGN)


# Start with Windows ---------------------------------------------------------------------------------------------

def startup_folder() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def launcher_command() -> tuple[Path, str]:
    """What the shortcut runs: the ``wele-launcher`` GUI script next to this interpreter, else ``pythonw -m``."""
    scripts = Path(sys.executable).parent
    exe = scripts / "wele-launcher.exe"
    if exe.is_file():
        return exe, ""
    pythonw = scripts / "pythonw.exe"
    return (pythonw if pythonw.is_file() else Path(sys.executable)), "-m wele.launcher"


class StartWithWindows:
    """The toggle: a shortcut in the Startup folder (off by default: nothing is created until the user asks)."""

    def __init__(self, folder: Path | None = None, *, create: object = None) -> None:
        self.folder = folder or startup_folder()
        self._create = create or _create_shortcut

    @property
    def path(self) -> Path:
        return self.folder / SHORTCUT_NAME

    def enabled(self) -> bool:
        return self.path.is_file()

    def set(self, on: bool) -> None:
        if on:
            target, arguments = launcher_command()
            self.folder.mkdir(parents=True, exist_ok=True)
            self._create(self.path, target, arguments, Path(__file__).resolve().parents[4])  # type: ignore[operator]
            log.info("Start with Windows: on (%s)", self.path)
        else:
            self.path.unlink(missing_ok=True)
            log.info("Start with Windows: off")


def _create_shortcut(path: Path, target: Path, arguments: str, workdir: Path) -> None:
    """A .lnk through the Windows Script Host (no extra dependency)."""
    def quote(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + quote(str(path)) + ");"
        f"$s.TargetPath = {quote(str(target))}; $s.Arguments = {quote(arguments)}; $s.WorkingDirectory = {quote(str(workdir))};"
        "$s.Description = 'WeLe launcher'; $s.Save()"
    )
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, capture_output=True,
                   timeout=30, creationflags=flags)
