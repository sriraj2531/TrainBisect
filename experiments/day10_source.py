"""Open a pinned TrainBisect source checkout in a fresh benchmark process."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DAY9_BASELINE = "af078425b31dedad0c3287d091ed4fefaadc5050"
DAY9_ARCHIVE_SHA256 = "6a696af44290fdf92b2e218cda7a5cf2a54e645b1dd1a93418b520f02c2641bf"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def git_output(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@contextmanager
def activated_source(path, revision):
    """Validate and import from one source. Invoke runners as scripts in separate processes."""
    path = Path(path).resolve()
    if "trainbisect" in sys.modules or "experiments" in sys.modules:
        raise RuntimeError("Start a fresh Python process and execute the experiment as a script.")
    with TemporaryDirectory(prefix="tb-source-") as temporary:
        if path.is_file():
            digest = file_sha256(path)
            if revision == DAY9_BASELINE and digest != DAY9_ARCHIVE_SHA256:
                raise ValueError("Frozen Day 9 archive SHA-256 mismatch. Use the supplied source ZIP.")
            with ZipFile(path) as archive:
                if archive.comment.decode("ascii") != revision:
                    raise ValueError("Git archive comment does not match the requested revision.")
                for member in archive.infolist():
                    subpath = PurePosixPath(member.filename)
                    if (not subpath.parts or subpath.parts[0] != "TrainBisect"
                        or ".." in subpath.parts or "\\" in member.filename
                        or any(":" in part for part in subpath.parts)
                        or ((member.external_attr >> 16) & 0o170000) == 0o120000):
                        raise ValueError("Unexpected source ZIP member: " + member.filename)
                archive.extractall(temporary)
            root = Path(temporary) / "TrainBisect"
            metadata = {"revision": revision, "method": "git_archive", "archive_sha256": digest}
        else:
            root = path
            if git_output(root, "rev-parse", "HEAD") != revision:
                raise ValueError("Source checkout HEAD differs from the requested revision.")
            if git_output(root, "status", "--porcelain", "--untracked-files=all"):
                raise ValueError("Use a clean source checkout or a pinned Git archive.")
            metadata = {"revision": revision, "method": "git_checkout"}
        if not (root / "trainbisect" / "__init__.py").is_file():
            raise ValueError("Source is missing the TrainBisect package.")
        sys.path.insert(0, str(root))
        try:
            yield metadata
        finally:
            sys.path.remove(str(root))
