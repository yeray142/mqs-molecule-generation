#!/usr/bin/env python
"""Verify chem.basis's per-element counts against the installed PennyLane (Phase 2b gate).

    uv run python scripts/check_chem_basis.py
    uv run python scripts/check_chem_basis.py --no-load-data   # skips sulfur

The entire sweep is PLANNED on chem.basis's table: which cells exist, what their
registers cost, which molecules are too big for a budget. That table is a set of
measured constants, and two of its conventions are version-dependent:

  * cc-pVDZ Cartesian (6d) vs spherical (5d) d shells -- PennyLane uses CARTESIAN,
    so carbon is 15 functions, not the textbook 14. A table built on the spherical
    convention under-predicts every cc-pVDZ register by 2 qubits per heavy atom.
  * which elements ship in PennyLane's bundled basis data at all -- sulfur does
    NOT, for any of these three basis sets, so CH2S needs ``load_data=True``.

If PennyLane changes either, every predicted qubit count silently becomes wrong
while the sweep still "runs". This script is what catches that, so run it after
any PennyLane upgrade and before trusting a new sweep.

It measures each element the same way the table was built: construct a probe
molecule, count its basis functions, and subtract the known hydrogen contribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from mqs_molecule_generation.chem.basis import (
    BASIS_SETS,
    BASIS_UNTRUSTED,
    REQUIRES_LOAD_DATA,
)

#: element -> (probe symbols, probe geometry in Bohr). Each probe is the element
#: plus hydrogens, whose own count is subtracted out. Geometry is irrelevant to
#: the basis-function count but must be physically sane for HF setup not to object.
PROBES: dict[str, tuple[list[str], np.ndarray]] = {
    "H": (["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])),
    "C": (["C", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 1.8, 1.4], [0.0, -1.8, 1.4]])),
    "N": (["N", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 1.8, 1.4], [0.0, -1.8, 1.4]])),
    "O": (["O", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]])),
    "S": (["S", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 1.8, 1.4], [0.0, -1.8, 1.4]])),
    # Tier B/C metals. Longer probe bonds, since metal-H distances are larger.
    "Fe": (["Fe", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 3.0, 0.0]])),
    "Mn": (["Mn", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 3.0, 0.0]])),
    "Cr": (["Cr", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 3.0, 0.0]])),
    "Mo": (["Mo", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 3.0, 0.0]])),
}


def measure(element: str, basis: str, h_count: int, load_data: bool) -> int | None:
    """Measured basis-function count for one element, or None if unavailable."""
    import pennylane as qml

    symbols, geometry = PROBES[element]
    n_h = sum(1 for s in symbols if s == "H")
    try:
        molecule = qml.qchem.Molecule(
            symbols, geometry, basis_name=basis, load_data=load_data
        )
    except Exception as exc:
        print(f"    {element:2s} {basis:8s} UNAVAILABLE: {type(exc).__name__}: "
              f"{str(exc)[:90]}")
        return None
    total = len(molecule.basis_set)
    if element == "H":
        # The hydrogen probe is H2, so divide rather than subtract -- returning the
        # total here reported 2x the per-atom count and flagged a false mismatch.
        return total // n_h
    return total - n_h * h_count


def pyscf_count(element: str, basis: str) -> int | None:
    """Independent Cartesian count from PySCF, or None if it cannot supply one.

    This is the cross-check that found both known defects: PennyLane matches PySCF's
    CARTESIAN count for every element that is sound, so an element matching neither
    convention is serving wrong data. Without PySCF installed the script can still
    check PennyLane against its own recorded table, but it cannot catch a case where
    both are wrong together.
    """
    try:
        from pyscf import gto
    except ImportError:
        return None
    try:
        return int(gto.M(atom=f"{element} 0 0 0", basis=basis, cart=True, verbose=0).nao)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--no-load-data", action="store_true",
        help="do not download basis data; skips elements that need it (sulfur)",
    )
    args = p.parse_args(argv)

    try:
        import pennylane as qml
    except ImportError:
        print("PennyLane is not installed; install with `uv sync --extra pennylane`.",
              file=sys.stderr)
        return 2

    print(f"PennyLane {qml.version()}")
    have_pyscf = pyscf_count("C", "sto-3g") is not None
    print("PySCF cross-check: " + ("enabled" if have_pyscf else
          "UNAVAILABLE (install pyscf to catch wrong-data defects)") + "\n")

    mismatches: list[str] = []
    unavailable: list[str] = []
    no_probe: list[str] = []
    disagreements: list[str] = []

    for basis, table in BASIS_SETS.items():
        print(f"  {basis}")
        h_count = table["H"]
        for element, expected in sorted(table.items()):
            if element not in PROBES:
                print(f"    {element:2s} {basis:8s} NO PROBE -- add one to PROBES")
                no_probe.append(f"{element}/{basis}")
                continue
            needs_download = element in REQUIRES_LOAD_DATA
            if needs_download and args.no_load_data:
                print(f"    {element:2s} {basis:8s} skipped (--no-load-data)")
                continue
            measured = measure(element, basis, h_count, load_data=needs_download)
            if measured is None:
                unavailable.append(f"{element}/{basis}")
                continue
            status = "ok" if measured == expected else "MISMATCH"
            reference = pyscf_count(element, basis)
            ref_str = ""
            if reference is not None:
                if reference == measured:
                    ref_str = f"  pyscf_cart={reference} ok"
                else:
                    ref_str = f"  pyscf_cart={reference} DISAGREES"
                    disagreements.append(
                        f"{element}/{basis}: PennyLane {measured}, PySCF Cartesian "
                        f"{reference}"
                    )
            print(f"    {element:2s} {basis:8s} table={expected:3d} measured={measured:3d}  "
                  f"{status}{ref_str}")
            if measured != expected:
                mismatches.append(
                    f"{element}/{basis}: table says {expected}, PennyLane says {measured}"
                )
        print()

    # Re-confirm the known defects. If PennyLane has since fixed one, the entry can be
    # removed from BASIS_UNTRUSTED and that basis reopened for Tier B.
    if have_pyscf and not args.no_load_data:
        print("  known-defect recheck (basis.BASIS_UNTRUSTED)")
        for (basis, element) in sorted(BASIS_UNTRUSTED):
            if element not in PROBES:
                continue
            measured = measure(element, basis, BASIS_SETS[basis].get("H", 1),
                               load_data=element in REQUIRES_LOAD_DATA)
            reference = pyscf_count(element, basis)
            if measured is None or reference is None:
                verdict = "still unusable (one side unavailable)"
            elif measured == reference:
                verdict = f"FIXED -- both now {measured}; consider reopening this basis"
            else:
                verdict = f"still wrong (PennyLane {measured} vs PySCF Cartesian {reference})"
            print(f"    {element:2s} {basis:8s} {verdict}")
        print()

    if mismatches:
        print("FAIL: chem.basis disagrees with the installed PennyLane:", file=sys.stderr)
        for line in mismatches:
            print(f"  - {line}", file=sys.stderr)
        print(
            "\nEvery predicted qubit count in the sweep is derived from this table, so "
            "fix BASIS_SETS before running any benchmark.",
            file=sys.stderr,
        )
        return 1

    if disagreements:
        print("WARNING: PennyLane disagrees with PySCF's Cartesian count:", file=sys.stderr)
        for line in disagreements:
            print(f"  - {line}", file=sys.stderr)
        print("  Add these to basis.BASIS_UNTRUSTED before sizing any cell from them.",
              file=sys.stderr)
    if no_probe:
        print(f"NOTE: no probe defined for: {', '.join(no_probe)} -- these were not checked")
    if unavailable:
        print(f"NOTE: unavailable in this environment: {', '.join(unavailable)}")
        print("Those elements' counts could not be confirmed here (network or "
              "basis-set-exchange missing); the molecules needing them will fail to build.")

    print("PASS: every measurable element matches chem.basis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
