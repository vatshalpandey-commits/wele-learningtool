"""The offline guarantee, enforced by Windows Firewall as well (ADR-0023, audit SEC-02, remediation 4.2).

WeLe only *writes* the rules: ``wele firewall script`` produces a PowerShell file that the user runs as administrator.
WeLe never changes the firewall itself, and ``wele doctor`` only reads whether the rules are there.

Rules are per program. They block every outbound connection of Qdrant and FFmpeg, which never need the network
(Windows Firewall does not filter loopback, so the API still reaches Qdrant on 127.0.0.1). Python is not blocked by
default: WeLe's virtual environment starts the shared Python interpreter of this PC, so a rule for it would cut every
Python program off the network. ``--include-python`` adds it anyway, for a PC used only for WeLe. ``wele setup models``
and YouTube links need the network, so disable the rules (``Disable-NetFirewallRule -Group 'WeLe offline'``) first.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from wele.config import Settings

GROUP = "WeLe offline"


@dataclass(frozen=True)
class Program:
    name: str
    path: Path


def programs(settings: Settings, *, include_python: bool = False) -> list[Program]:
    """The executables the rules cover, as found on this PC (missing ones are left out)."""
    found: list[Program] = []
    if Path(settings.qdrant_exe).is_file():
        found.append(Program("Qdrant", Path(settings.qdrant_exe)))
    ffmpeg = Path(settings.ffmpeg_path) if settings.ffmpeg_path else (Path(p) if (p := shutil.which("ffmpeg")) else None)
    if ffmpeg is not None and ffmpeg.is_file():
        found.append(Program("FFmpeg", ffmpeg))
        ffprobe = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
        if ffprobe.is_file():
            found.append(Program("FFprobe", ffprobe))
    if include_python:
        base = Path(getattr(sys, "_base_executable", sys.executable))
        found.append(Program("Python (every Python program on this PC)", base))
    return found


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def script(found: list[Program]) -> str:
    """A PowerShell script that replaces the WeLe rules with one outbound block rule per program."""
    lines = [
        "# WeLe offline rules (ADR-0023). Run in PowerShell as administrator. WeLe itself never runs this.",
        "# To undo:            Remove-NetFirewallRule -Group 'WeLe offline'",
        "# Before `wele setup models` or a YouTube link:  Disable-NetFirewallRule -Group 'WeLe offline'",
        "#Requires -RunAsAdministrator",
        f"Remove-NetFirewallRule -Group {_quote(GROUP)} -ErrorAction SilentlyContinue",
    ]
    for program in found:
        lines.append(f"New-NetFirewallRule -DisplayName {_quote('WeLe offline: ' + program.name)} -Group {_quote(GROUP)} "
                     f"-Direction Outbound -Action Block -Program {_quote(str(program.path))} | Out-Null")
    lines.append(f"Get-NetFirewallRule -Group {_quote(GROUP)} | Select-Object DisplayName, Enabled, Action")
    return "\n".join(lines) + "\n"


def rules_present(run: object = subprocess.run) -> int | None:
    """How many enabled WeLe rules exist, or None when it cannot be read (not Windows, PowerShell missing)."""
    command = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
               f"(Get-NetFirewallRule -Group {_quote(GROUP)} -ErrorAction SilentlyContinue | Where-Object Enabled -eq True | Measure-Object).Count"]
    try:
        done = run(command, capture_output=True, text=True, timeout=20)  # type: ignore[operator]
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return int(str(done.stdout).strip() or "0") if done.returncode == 0 else None
    except ValueError:
        return None


# Encryption at rest (ADR-0023): WeLe relies on the drive's encryption and only reports it -----------------------

BITLOCKER_STATES = {1: "on", 2: "off", 3: "turning on", 4: "turning off", 5: "suspended", 6: "on (locked)"}


def bitlocker_state(path: Path, run: object = subprocess.run) -> str | None:
    """BitLocker (or device encryption) on the drive holding ``path``: on, off, suspended, ...; None when unknown.
    Read through the shell's ``System.Volume.BitLockerProtection`` property, which needs no administrator rights."""
    drive = Path(path).resolve().drive
    if not drive:
        return None
    command = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
               f"(New-Object -ComObject Shell.Application).NameSpace({_quote(drive)}).Self.ExtendedProperty('System.Volume.BitLockerProtection')"]
    try:
        done = run(command, capture_output=True, text=True, timeout=20)  # type: ignore[operator]
        return BITLOCKER_STATES.get(int(str(done.stdout).strip())) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
