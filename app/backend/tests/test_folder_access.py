"""R24 (ADR-0017): `wele doctor` says when other Windows accounts can read the data root; it never changes the folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wele.operations import folder_access
from wele.operations.folder_access import Entry, broad_readers, fix_command, read_entries


def fake_run(stdout: str, code: int = 0) -> Any:
    calls: list[list[str]] = []

    def run(command: list[str], **_: Any) -> Any:
        calls.append(command)
        return SimpleNamespace(stdout=stdout, returncode=code)

    run.calls = calls  # type: ignore[attr-defined]
    return run


# What Get-Acl gave for C:\dev\WeLe\local-storage on the user's PC (2026-12-01), including a generic-rights entry.
INHERITED = [
    {"sid": "S-1-5-32-544", "allow": True, "rights": 2032127},
    {"sid": "S-1-5-18", "allow": True, "rights": 2032127},
    {"sid": "S-1-5-32-545", "allow": True, "rights": 1179817},
    {"sid": "S-1-5-11", "allow": True, "rights": 1245631},
    {"sid": "S-1-5-11", "allow": True, "rights": -536805376},
]


def test_the_inherited_list_under_c_dev_lets_every_account_read() -> None:
    run = fake_run(json.dumps(INHERITED))
    entries = read_entries(Path("C:/dev/WeLe/local-storage"), run)
    assert entries is not None and len(entries) == 5
    assert broad_readers(entries) == ["Authenticated Users", "Users"]
    command = run.calls[0][-1]
    assert "Get-Acl -LiteralPath 'C:" in command and "Set-Acl" not in command and "icacls" not in command  # read only


def test_a_folder_only_its_owner_can_open_is_fine() -> None:
    owner_only = [Entry("S-1-5-21-1-2-3-1001", True, 2032127), Entry("S-1-5-18", True, 2032127), Entry("S-1-5-32-544", True, 2032127)]
    assert broad_readers(owner_only) == []


def test_a_deny_or_a_right_that_cannot_read_does_not_count() -> None:
    assert broad_readers([Entry("S-1-1-0", False, 2032127)]) == []
    assert broad_readers([Entry("S-1-1-0", True, 0x4)]) == []  # append data only
    assert broad_readers([Entry("S-1-1-0", True, 0x80000000)]) == ["Everyone"]  # GENERIC_READ


def test_one_entry_unknown_output_and_a_failed_command() -> None:
    assert read_entries(Path("C:/x"), fake_run(json.dumps(INHERITED[0]))) == [Entry("S-1-5-32-544", True, 2032127)]
    assert read_entries(Path("C:/x"), fake_run("not json")) is None
    assert read_entries(Path("C:/x"), fake_run("[]", code=1)) is None
    assert read_entries(Path("C:/x"), fake_run('[{"sid": "S-1-1-0"}]')) is None


def test_a_quote_in_the_path_stays_inside_the_string() -> None:
    run = fake_run("[]")
    read_entries(Path("C:/it's"), run)
    assert "'C:\\it''s'" in run.calls[0][-1] or "'C:/it''s'" in run.calls[0][-1]


def test_the_fix_keeps_only_the_user_system_and_administrators() -> None:
    command = fix_command(Path("C:/dev/WeLe/local-storage"))
    assert command.startswith('icacls "') and "/inheritance:r" in command
    assert "%USERNAME%:(OI)(CI)F" in command and "*S-1-5-18" in command and "*S-1-5-32-544" in command


@pytest.mark.skipif(sys.platform != "win32", reason="reads a real Windows access list")
def test_the_real_reader_works_on_this_pc(tmp_path: Path) -> None:
    entries = folder_access.read_entries(tmp_path)
    assert entries is not None and all(e.sid.startswith("S-1-") for e in entries)
