"""Windows Firewall rules and drive encryption (ADR-0023): WeLe writes and reads, never changes them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wele.config import Settings
from wele.operations import firewall


def fake_run(stdout: str, code: int = 0) -> Any:
    calls: list[list[str]] = []

    def run(command: list[str], **_: Any) -> Any:
        calls.append(command)
        return SimpleNamespace(stdout=stdout, returncode=code)

    run.calls = calls  # type: ignore[attr-defined]
    return run


def test_the_script_blocks_each_program_outbound_and_can_be_undone(tmp_path: Path, settings: Settings) -> None:
    qdrant, ffmpeg = tmp_path / "qdrant.exe", tmp_path / "bin" / "ffmpeg.exe"
    ffmpeg.parent.mkdir()
    for path in (qdrant, ffmpeg, ffmpeg.with_name("ffprobe.exe")):
        path.write_bytes(b"MZ")
    local = settings.model_copy(update={"qdrant_exe": qdrant, "ffmpeg_path": ffmpeg})
    found = firewall.programs(local)
    assert [p.name for p in found] == ["Qdrant", "FFmpeg", "FFprobe"]  # Python only on request: it is every Python program
    assert "Python" in [p.name.split()[0] for p in firewall.programs(local, include_python=True)]
    text = firewall.script(found)
    assert text.count("New-NetFirewallRule") == 3 and text.count("-Direction Outbound -Action Block") == 3
    assert "Remove-NetFirewallRule -Group 'WeLe offline'" in text and "#Requires -RunAsAdministrator" in text
    assert f"-Program '{qdrant}'" in text


def test_a_quote_in_a_path_cannot_break_out_of_the_script() -> None:
    text = firewall.script([firewall.Program("Odd", Path("C:/it's/x.exe"))])
    assert "-Program 'C:\\it''s\\x.exe'" in text or "-Program 'C:/it''s/x.exe'" in text


def test_reading_the_rules_and_the_encryption_state_runs_only_read_commands() -> None:
    run = fake_run("3\n")
    assert firewall.rules_present(run) == 3
    assert "Get-NetFirewallRule" in run.calls[0][-1] and "New-" not in run.calls[0][-1] and "Set-" not in run.calls[0][-1]
    assert firewall.rules_present(fake_run("", code=1)) is None
    assert firewall.bitlocker_state(Path("C:/dev"), fake_run("1")) == "on"
    assert firewall.bitlocker_state(Path("C:/dev"), fake_run("2")) == "off"
    assert firewall.bitlocker_state(Path("C:/dev"), fake_run("5")) == "suspended"
    assert firewall.bitlocker_state(Path("C:/dev"), fake_run("")) is None  # no BitLocker on this edition, or unknown
