"""Contracted basis-function counts per element, so register sizes are known before building.

Why this table exists at all: ``qml.qchem.molecular_hamiltonian`` has to run a
Hartree-Fock calculation before it can tell you how many qubits it produced, and
for benzene/cc-pVDZ that is expensive enough that discovering "240 spin orbitals,
won't fit" AFTER the integral transform is the wrong order. These counts let the
sweep enumerate and filter cells first and build only the ones that fit.

PROVENANCE -- every number below was MEASURED against PennyLane 0.45.1, not
recalled: ``len(qml.qchem.Molecule(symbols, geometry, basis_name=b).basis_set)``
for a probe molecule per element, with the hydrogen contribution subtracted.
``scripts/check_chem_basis.py`` re-runs exactly that check against whatever
PennyLane version is installed and fails loudly on a mismatch, because these are
convention-dependent (see below) and a silent library change would corrupt every
predicted qubit count downstream.

Two conventions bit us during that measurement and are worth stating outright:

  * cc-pVDZ uses **Cartesian** d shells (6 functions) in PennyLane, not spherical
    (5). So carbon is 3s + 2p + 1d = 3 + 6 + 6 = 15, NOT the 14 you get from the
    textbook spherical count. Water/cc-pVDZ is 25 basis functions, not 24. Any
    table built from the spherical convention under-predicts every cc-pVDZ
    register by 2 qubits per heavy atom.
  * Sulfur is **absent from PennyLane's bundled basis-set data** for all three of
    these basis sets. Building CH2S requires ``load_data=True``, which downloads
    from Basis Set Exchange and therefore needs the ``basis-set-exchange``
    package and network access. The S counts below were measured with that flag.
    ``requires_load_data`` records which elements this applies to.
"""

from __future__ import annotations

#: Elements needing ``load_data=True`` (not in PennyLane's bundled basis data).
#: Measured, not assumed: PennyLane raises ValueError("The requested basis set
#: data is not available for S") without the flag, for every basis set here.
REQUIRES_LOAD_DATA: frozenset[str] = frozenset({"S", "Fe", "Mn", "Cr", "Mo"})
# Measured: PennyLane raises ValueError("The requested basis set data is not
# available for <el>") without load_data=True for every one of these, in every
# basis set here. The transition metals were added when Tier B was scoped.

#: basis name -> element symbol -> number of contracted basis functions.
#: Measured against PennyLane 0.45.1; see module docstring and
#: scripts/check_chem_basis.py. Only the elements Tier A needs are listed --
#: an unlisted element raises rather than falling back to a guess, because a
#: wrong count here silently produces a wrong qubit budget.
BASIS_SETS: dict[str, dict[str, int]] = {
    # 1s on H; 1s2s2p on first row; +3s3p on second row; +3d4s4p on the metals.
    "sto-3g": {"H": 1, "C": 5, "N": 5, "O": 5, "S": 9, "Fe": 19, "Mn": 19, "Cr": 19},
    # H: 2s. First row: 1s + 2x2s + 2x2p = 1 + 2 + 6 = 9. Second row: +3s/3p split.
    "6-31g": {"H": 2, "C": 9, "N": 9, "O": 9, "S": 13, "Fe": 29, "Mn": 29, "Cr": 29},
    # CARTESIAN d (6 functions). H: 2s1p = 5. First row: 3s2p1d = 3 + 6 + 6 = 15.
    # Second row: 4s3p1d = 4 + 9 + 6 = 19. Transition metals: see BASIS_UNTRUSTED.
    "cc-pvdz": {"H": 5, "C": 15, "N": 15, "O": 15, "S": 19},
}

#: (basis, element) pairs where PennyLane's own basis data is WRONG, measured against
#: PySCF as an independent source. These are refused by ``n_basis_functions`` rather
#: than recorded, because a wrong count here silently mis-sizes every cell built from
#: it -- and the failure would look like a result, not a bug.
#:
#: How these were established: ``pyscf.gto.M(atom=..., basis=...).nao`` in both the
#: spherical and Cartesian conventions, compared against
#: ``len(qml.qchem.Molecule(...).basis_set)``. For every element Tier A needs, and for
#: Fe/Mn/Cr at STO-3G and 6-31G, PennyLane matches the Cartesian count exactly. The two
#: below match NEITHER convention:
#:
#:      Fe cc-pVDZ   PySCF 43 (spherical) / 49 (Cartesian)   PennyLane 39
#:      Mo STO-3G    PySCF 27 (spherical) / 29 (Cartesian)   PennyLane 19
#:
#: 49 - 39 = 10 = exactly one Cartesian f shell, so PennyLane appears to drop the f
#: functions from cc-pVDZ for the first-row transition metals. And Mo's 19 is precisely
#: Fe's Cartesian STO-3G count, so PennyLane looks to be serving the wrong element
#: entirely; it also raises KeyError('42') for Mo at 6-31G and cc-pVDZ.
#:
#: Consequences for this phase: **Tier B must not use cc-pVDZ** (STO-3G and 6-31G are
#: sound for Fe/Mn/Cr), and **FeMoco is blocked at the basis-data level** regardless of
#: its size, because Mo cannot be represented correctly in any of these three bases.
BASIS_UNTRUSTED: dict[tuple[str, str], str] = {
    ("cc-pvdz", "Fe"): (
        "PennyLane reports 39 basis functions for Fe/cc-pVDZ; PySCF gives 43 spherical "
        "and 49 Cartesian. The 10-function gap is exactly one Cartesian f shell, so "
        "PennyLane is dropping cc-pVDZ's f functions. Use STO-3G or 6-31G for Fe."
    ),
    ("cc-pvdz", "Mn"): "Same f-shell discrepancy as Fe/cc-pVDZ; use STO-3G or 6-31G.",
    ("cc-pvdz", "Cr"): "Same f-shell discrepancy as Fe/cc-pVDZ; use STO-3G or 6-31G.",
    ("sto-3g", "Mo"): (
        "PennyLane reports 19 basis functions for Mo/STO-3G, which is Fe's count; PySCF "
        "gives 27 spherical / 29 Cartesian. PennyLane appears to serve the wrong "
        "element's data, and raises KeyError('42') for Mo at 6-31G and cc-pVDZ. Mo "
        "cannot be represented correctly here, which blocks FeMoco."
    ),
    ("6-31g", "Mo"): "PennyLane raises KeyError('42') for Mo at 6-31G.",
    ("cc-pvdz", "Mo"): "PennyLane raises KeyError('42') for Mo at cc-pVDZ.",
}

#: Canonical ordering, smallest first -- the sweep's basis axis.
BASIS_ORDER: tuple[str, ...] = ("sto-3g", "6-31g", "cc-pvdz")


class BasisSetError(ValueError):
    """An unknown basis set, or an element with no measured count for it.

    Raised for a mistake in the REQUEST -- a basis name that does not exist, or an
    element nobody has measured. These are caller errors: they apply to the whole
    invocation, so the sweep aborts rather than skipping cells.
    """


class UntrustedBasisError(BasisSetError):
    """This basis set's data is wrong for one of these elements in this PennyLane version.

    Distinct from ``BasisSetError`` because it is a property of ONE (basis, element)
    pair, not of the request: Fe is fine at STO-3G and 6-31G and only broken at
    cc-pVDZ. So the sweep skips the affected cells with the reason recorded and
    carries on with the rest, the same as any other unbuildable cell -- an aborted
    run would make a correct refusal look like a crash.
    """


def normalise_basis(basis: str) -> str:
    """Lower-case and accept the common spellings (``cc-pVDZ``, ``CC-PVDZ``, ``6-31G``)."""
    key = basis.strip().lower()
    if key not in BASIS_SETS:
        raise BasisSetError(
            f"unknown basis set {basis!r}; this track covers {sorted(BASIS_SETS)}. "
            "Add it to BASIS_SETS only with MEASURED per-element counts "
            "(scripts/check_chem_basis.py), never recalled ones."
        )
    return key


def n_basis_functions(symbols: list[str], basis: str) -> int:
    """Total contracted basis functions = number of spatial molecular orbitals.

    Args:
        symbols: Element symbols, one per atom (repeats allowed, order irrelevant).
        basis: Basis-set name; case-insensitive.

    Raises:
        BasisSetError: Unknown basis, or an element with no measured count.
    """
    key = normalise_basis(basis)
    table = BASIS_SETS[key]

    untrusted = sorted({s for s in symbols if (key, s) in BASIS_UNTRUSTED})
    if untrusted:
        reasons = "; ".join(f"{s}: {BASIS_UNTRUSTED[(key, s)]}" for s in untrusted)
        raise UntrustedBasisError(
            f"{key} basis data is not trustworthy for {untrusted} in this PennyLane "
            f"version, so no cell may be sized from it. {reasons}"
        )

    missing = sorted({s for s in symbols if s not in table})
    if missing:
        raise BasisSetError(
            f"no measured {key} basis-function count for {missing}. Measure it with "
            f"scripts/check_chem_basis.py and add it to BASIS_SETS -- do not estimate, "
            f"since cc-pVDZ in particular depends on the Cartesian/spherical d convention."
        )
    return sum(table[s] for s in symbols)


def n_spin_orbitals(symbols: list[str], basis: str) -> int:
    """Spin orbitals = 2 x spatial orbitals. This is the FULL-space qubit count under JW."""
    return 2 * n_basis_functions(symbols, basis)


def requires_load_data(symbols: list[str]) -> bool:
    """Whether building this molecule needs PennyLane's ``load_data=True`` (network).

    True as soon as one atom is in REQUIRES_LOAD_DATA. Callers should surface this
    before a long sweep rather than letting the download fail mid-run.
    """
    return any(s in REQUIRES_LOAD_DATA for s in symbols)
