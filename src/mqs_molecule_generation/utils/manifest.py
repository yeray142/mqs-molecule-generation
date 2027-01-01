"""Per-run manifest: git SHA, lockfile hash, dependency versions.

Attached to every BenchmarkRecord via tags or hook.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pydantic


def _find_repo_root() -> Path | None:
    """The checkout this module lives in, or None if it is an installed copy.

    Walks up looking for a ``.git`` directory rather than counting path
    segments: from a source checkout that is ``parents[3]``, but from a wheel
    in site-packages the same count lands on ``lib/python3.x``, which would
    make every run record another project's git state.
    """
    for candidate in Path(__file__).resolve().parents:
        if (candidate / ".git").exists():
            return candidate
    return None


#: None when running from an installed wheel with no checkout around it, in
#: which case there is no commit or lockfile to record.
_REPO_ROOT = _find_repo_root()


class RunManifest(pydantic.BaseModel):
    """Per-run metadata manifest.

    Captures: git SHA, lockfile hash, Python version, key package versions.
    Attached to every BenchmarkRecord via tags or hook.
    """

    git_sha: str
    git_dirty: bool
    lockfile_hash: str
    python_version: str
    package_versions: dict[str, str]

    @classmethod
    def build(cls) -> RunManifest:
        """Build manifest from current environment."""
        if _REPO_ROOT is None:
            return cls(
                git_sha="unknown",
                git_dirty=False,
                lockfile_hash="no-lockfile",
                python_version=_python_version(),
                package_versions=_get_package_versions(),
            )

        # Git SHA. Run in the repository root so the recorded commit is the
        # code's, whatever directory the run was launched from.
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=_REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            git_dirty = bool(
                subprocess.check_output(
                    ["git", "diff", "--stat"],
                    cwd=_REPO_ROOT,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
            )
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            # No repository, or no git on PATH (an installed wheel, a tarball).
            git_sha = "unknown"
            git_dirty = False

        # Lockfile hash. Resolved against the repository root, not the
        # working directory, so a run launched from anywhere records the
        # same hash.
        lockfile = _REPO_ROOT / "uv.lock"
        if lockfile.exists():
            lockfile_hash = hashlib.sha256(lockfile.read_bytes()).hexdigest()[:16]
        else:
            lockfile_hash = "no-lockfile"

        return cls(
            git_sha=git_sha,
            git_dirty=git_dirty,
            lockfile_hash=lockfile_hash,
            python_version=_python_version(),
            package_versions=_get_package_versions(),
        )


def _python_version() -> str:
    v = sys.version_info
    return f"{v.major}.{v.minor}.{v.micro}"


#: Packages whose versions are recorded in every manifest. Keys are import
#: names; the distribution name differs for hydra (``hydra-core``).
_PACKAGES: tuple[str, ...] = ("torch", "pennylane", "rdkit", "hydra", "numpy", "click")

#: Import name -> distribution name, where the two differ.
_DISTRIBUTION_NAMES = {"hydra": "hydra-core"}


def _get_package_versions() -> dict[str, str]:
    """Record the version of each package in :data:`_PACKAGES`.

    Read through ``importlib.metadata`` rather than a ``__version__``
    attribute: Click deprecated its attribute in 8.2, and reading metadata
    does not import the package.
    """
    versions: dict[str, str] = {}
    for pkg in _PACKAGES:
        dist = _DISTRIBUTION_NAMES.get(pkg, pkg)
        try:
            versions[pkg] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def build_manifest() -> RunManifest:
    """Build a manifest describing the current checkout and environment.

    Not cached: every call re-reads the git state, so a manifest built after
    a commit reflects that commit. Each call spawns two ``git`` subprocesses,
    which is why nothing builds one at import time -- build it where a run
    actually needs to record its provenance.
    """
    return RunManifest.build()
