"""Small, pinned source archives used only by historical offline comparisons."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ARCHIVES = {
    "tool-prefix.zip": "27f2ba6a006ea3b1e26cad6d99e4df6373907676d2e66f05f62ccd29efc4397b",
    "session-t0.zip": "3ec83e32a6cced1663f24d213d6281d319b0dbf2e9e5c1c412ff1c6249b12de1",
    "consent-first.zip": "88f3a80409b91f2c98e1dbdf59cd486109bc9d66b003b5b9573b1b1fe52e1e76",
    "observation-original.zip": "fbfa0022f8464cf137c85291d962ee00f46d52c1594433694ea1ffc60e2eebcf",
}
_MEMBER = re.compile(
    r"app/(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py"
    r"|app/skills/definitions/[a-z_]+\.json"
    r"|(?:context|settings|tool_loop)\.py",
    re.ASCII,
)


def scratch(root: Path) -> Path:
    """Create the disposable working directory lazily, also on a clean checkout."""
    path = root.resolve() / "eval/.tmp"
    if path.resolve() != path:
        raise ValueError("Unexpected temporary directory link")
    path.mkdir(parents=True, exist_ok=True)
    return path


def report_folder(root: Path) -> Path:
    """Keep reruns separate from all archived observations."""
    folder = scratch(root) / "reports"
    if folder.resolve() != folder:
        raise ValueError("Unexpected report directory link")
    folder.mkdir(exist_ok=True)
    return folder


def read_fixture(archive: Path) -> dict[str, bytes]:
    """Verify the full ZIP before exposing source or skills to a replay worker."""
    if archive.name not in ARCHIVES or archive.resolve() != FIXTURES / archive.name:
        raise ValueError("Unknown replay archive")
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVES[archive.name]:
        raise ValueError("Replay archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        members = bundle.namelist()
        if len({s.casefold() for s in members}) != len(members) or not all(
            _MEMBER.fullmatch(s) for s in members
        ):
            raise ValueError("Invalid replay archive member")
        return {name: bundle.read(name) for name in members}


def restore(archive: Path, target: Path) -> None:
    """Restore pinned Python and skill bytes as fresh regular files under a replay workspace."""
    members = read_fixture(archive)
    if target.resolve() != target.absolute():
        raise ValueError("Unexpected replay target link")
    target.mkdir(parents=True, exist_ok=False)
    for name, data in members.items():
        destination = target / name
        if not destination.resolve().is_relative_to(target):
            raise ValueError("Archive member outside replay directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            file.write(data)
