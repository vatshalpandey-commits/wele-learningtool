"""Who else can read the data root (risk R24, ADR-0017): a read-only look at the folder's access list.

The session token keeps other programs out of the API, but not out of the files: when the data root inherits an access
list that lets every account on the PC read it (the usual case under ``C:\\dev``), another Windows account can open the
videos, transcripts, questions and notes directly. ``wele doctor`` warns about that. WeLe never changes the access
list itself; the warning gives the command to run.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Accounts that stand for "anyone on this PC" (well-known SIDs, the same on every language of Windows).
BROAD = {
    "S-1-1-0": "Everyone",
    "S-1-5-7": "Anonymous",
    "S-1-5-4": "Interactive users",
    "S-1-5-11": "Authenticated Users",
    "S-1-5-32-545": "Users",
    "S-1-5-32-546": "Guests",
}
# FILE_READ_DATA / FILE_LIST_DIRECTORY, GENERIC_READ, GENERIC_ALL
READ_BITS = 0x1 | 0x80000000 | 0x10000000


@dataclass(frozen=True)
class Entry:
    sid: str
    allow: bool
    rights: int


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def read_entries(path: Path, run: object = subprocess.run) -> list[Entry] | None:
    """The folder's access entries (SID, allow or deny, rights), or None when they cannot be read. Read only."""
    script = (f"$a = (Get-Acl -LiteralPath {_quote(str(path))}).Access | ForEach-Object {{ [pscustomobject]@{{ "
              "sid = $_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value; "
              "allow = ($_.AccessControlType -eq 'Allow'); rights = [int64]$_.FileSystemRights } }; "
              "ConvertTo-Json -Compress -InputObject @($a)")
    try:
        done = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],  # type: ignore[operator]
                   capture_output=True, text=True, timeout=20)
        if done.returncode != 0:
            return None
        rows = json.loads(str(done.stdout).strip() or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if isinstance(rows, dict):
        rows = [rows]
    try:
        return [Entry(str(r["sid"]), bool(r["allow"]), int(r["rights"]) & 0xFFFFFFFF) for r in rows]
    except (KeyError, TypeError, ValueError):
        return None


def broad_readers(entries: list[Entry]) -> list[str]:
    """The names of the "anyone on this PC" accounts that may read the folder, in a stable order."""
    names = {BROAD[e.sid] for e in entries if e.allow and e.sid in BROAD and e.rights & READ_BITS}
    return sorted(names)


def fix_command(path: Path) -> str:
    """What to run (in Command Prompt, as yourself) so only you, SYSTEM and administrators can open the folder."""
    return (f'icacls "{path}" /inheritance:r /grant:r "%USERNAME%:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F" '
            '"*S-1-5-32-544:(OI)(CI)F"')
