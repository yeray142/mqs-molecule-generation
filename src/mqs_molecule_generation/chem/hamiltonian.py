"""The single boundary between this track and PennyLane's quantum chemistry stack.

Every call into ``qml.qchem`` goes through ``build_hamiltonian`` here. Two reasons
it is isolated in one small module:

  * PennyLane is an optional extra in this repo (``uv sync --extra pennylane``), so
    the import is deferred to call time and the registry, basis table, active-space
    rules and sweep enumeration all work -- and are all tested -- without it.
  * It makes the expensive, environment-dependent step injectable. Tests exercise
    the surrounding logic against a fake builder, and the real builder is checked
    separately against molecules whose answers are known.

THE CROSS-CHECK THAT MATTERS. ``chem.basis`` predicts register sizes from a table
of per-element basis-function counts, and the whole sweep is planned on those
predictions. ``build_hamiltonian`` therefore compares the qubit count PennyLane
actually returns against the predicted one and raises on a mismatch instead of
recording the surprise. A silent disagreement would mean every planned cell in the
sweep was sized wrongly, which is exactly the failure that would be hardest to
notice from the results alone.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mqs_molecule_generation.chem.active_space import QubitMapping
from mqs_molecule_generation.chem.sweep import SweepCell

#: Electronic-structure backends PennyLane can use to build the Hamiltonian.
#:
#: ``dhf`` is PennyLane's own differentiable Hartree-Fock: pure Python, no extra
#: dependency, and the only option if the Hamiltonian needs to be differentiated
#: with respect to geometry. Its cost grows roughly as N^4 in basis functions, and
#: that is not a mild constant factor -- MEASURED on this project's Tier A cells:
#:
#:      molecule   basis functions   dhf        pyscf
#:      H2O                      7   0.8 s      0.2 s
#:      C2H4                    14    14 s        --
#:      CH2S                    16    36 s        --
#:      C6H6                    36   ~15 MIN     2.8 s
#:
#: So benzene and pyrazine are effectively unrunnable under ``dhf`` (three budgets
#: x ~15 min each, per basis), while ``pyscf`` finishes them in seconds. Prefer
#: ``pyscf`` for anything past roughly 20 basis functions.
#:
#: VERIFIED EQUIVALENCE, and its one exception. On H2/CAS(2,2), H2O/CAS(6,5),
#: H2O/CAS(10,7) and NH3/CAS(4,5) the two backends return IDENTICAL qubit counts
#: and IDENTICAL Pauli term counts, and their HF energies agree to ~2e-8. But the
#: coefficient 1-norms agree only to ~1e-6 for H2 and H2O and differ by 0.22
#: (0.3%) for NH3. The cause is not SCF convergence -- it is active-space orbital
#: selection under degeneracy: NH3's HOMO is a degenerate pair, and which member
#: lands in a 5-orbital active space is not uniquely determined. Benzene (D6h) has
#: the same degeneracy.
#:
#: Consequence: qubit and term counts are safe to compare across backends; the
#: coefficient 1-norm is NOT. ``ResourceReport.method`` records which backend
#: produced every row so a table cannot silently mix them.
BUILD_METHODS: tuple[str, ...] = ("dhf", "pyscf", "openfermion", "pyscf_symmetry")

#: The two-electron integral permutation taking PySCF's chemist notation (pq|rs) to
#: the ordering ``qml.qchem.fermionic_observable`` expects.
#:
#: DETERMINED BY VALIDATION, not from documentation. Six of the 24 permutations
#: reproduce PySCF's CASCI energy for H2O CAS(6,5)/STO-3G to ~1e-13 Ha -- they are
#: equivalent under the 8-fold permutational symmetry of real ERIs -- and this is one
#: of them. Matching the TERM COUNT alone is not sufficient: those same six all give
#: 252 terms, but so would a wrong convention that happened to preserve sparsity, and
#: the first permutation tried here reproduced 252 terms while being wrong by 3.5e-2 Ha
#: in the energy. ``_check_against_casci`` is the gate that catches that.
_ERI_PERMUTATION: tuple[int, int, int, int] = (1, 2, 3, 0)

#: THE TIER B FEASIBILITY GATE, measured against PennyLane 0.45.1.
#:
#: ``dhf`` and ``pyscf`` both REFUSE open-shell systems outright:
#:
#:      molecular_hamiltonian(..., mult=3, method="dhf")   -> ValueError
#:      molecular_hamiltonian(..., mult=3, method="pyscf") -> ValueError
#:      "Open-shell systems are not supported for the requested backend.
#:       Use method = 'openfermion' or change the charge or spin multiplicity."
#:
#: ``openfermion`` does support them -- verified on O2 (mult=3, CAS(4,4)): 8 qubits,
#: 81 terms, versus 61 terms for the closed-shell singlet at the same active space.
#: It needs the ``openfermion`` and ``openfermionpyscf`` packages.
#:
#: **Every Tier B and Tier C molecule is open-shell**, so the whole of the rest of
#: this phase runs on a backend that Tier A never touched. That is worth stating
#: plainly: Tier A's results were produced by code paths that cannot build a single
#: Tier B molecule, so the backend is a variable to control, not an implementation
#: detail. ``build_hamiltonian`` refuses an open-shell cell on a closed-shell-only
#: backend rather than letting PennyLane's message surface unexplained.
#:
#: openfermion also enforces an active-electron parity rule tied to the spin state
#: ("For a reference state with multiplicity 2, the number of active electrons (4)
#: should be odd"). ``ActiveSpace.validate`` already implies that rule transitively
#: from its core-parity and multiplicity-consistency checks.
OPEN_SHELL_METHODS: frozenset[str] = frozenset({"openfermion", "pyscf_symmetry"})

#: THE MOST IMPORTANT TIER B CAVEAT, measured on Fe2S2.
#:
#: For a system with a degenerate open-shell manifold, the Pauli term count is **not a
#: well-defined property of the molecule**. It depends on which orbitals the SCF returns
#: from within the degenerate subspace, and that choice is not unique.
#:
#: Measured on Fe2S2 CAS(10,11)/STO-3G -- the SAME cell, built repeatedly:
#:
#:      multithreaded (default)   raw 7932 / 18260 / 16024 / 17492
#:                                significant 5806 / 13770 / 11710 / 14026
#:                                -> 73% spread, a factor of 2.4
#:      single-threaded           raw 6422, significant 5394, every run identical
#:
#: Cause: threaded LAPACK returns different (equally valid) eigenvectors within the
#: 10-orbital Fe 3d manifold on different runs. Different active orbitals give different
#: integral sparsity, hence wildly different term counts.
#:
#: Two consequences, and the second is the one that matters:
#:
#:  1. Pin the BLAS threads for any open-shell run, or the numbers are not reproducible:
#:         OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
#:  2. That makes the answer REPRODUCIBLE but not CANONICAL. The single-threaded value
#:     (5394) lies below the entire multithreaded spread, so it is one gauge choice
#:     among many, not the molecule's term count. A different orbital basis within the
#:     degenerate manifold is equally physical and gives a different number.
#:
#: So a Tier B term count must be reported with its thread setting and understood as
#: gauge-dependent. Planning hardware from a single such number can be wrong by 2.4x.
#: Fixing this properly needs symmetry-adapted or localised active orbitals, which
#: would make the gauge explicit rather than incidental -- that is the natural next
#: piece of work for Tier B.
#:
#: This is the same mechanism as Tier A's residual noise floor, hugely amplified: Tier A's
#: molecules have 2-3 degenerate frontier pairs and varied by ~2%; Fe2S2's 3d manifold is
#: ten near-degenerate orbitals and varies by 73%.
THREAD_SENSITIVE_DEGENERACY = True


def thread_warning(multiplicity: int) -> str | None:
    """A warning for an open-shell build on more than one BLAS thread, or None.

    See ``THREAD_SENSITIVE_DEGENERACY``. Checks the usual BLAS thread variables; if
    none is set to 1, an open-shell build is not reproducible.
    """
    import os

    if multiplicity == 1:
        return None
    pinned = any(
        os.environ.get(var) == "1"
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )
    if pinned:
        return None
    return (
        "open-shell build with BLAS threads unpinned: term counts are NOT reproducible "
        "(Fe2S2 varied 73% across identical runs). Re-run with "
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, and note that even "
        "then the count is one orbital-gauge choice, not the molecule's term count "
        "(see chem.hamiltonian.THREAD_SENSITIVE_DEGENERACY)."
    )

#: Rough wall-clock model, for warning BEFORE a sweep rather than after.
#: Fitted to the measured anchors above (dhf: ~36 s at 16 basis functions, scaling
#: as N^4; pyscf: dominated by setup at these sizes). Order of magnitude only --
#: it exists so that "benzene under dhf will take about a quarter of an hour per
#: cell" is visible in --plan-only, not to predict a runtime precisely.
_DHF_SECONDS_PER_BF4 = 36.0 / 16.0**4


def estimate_build_seconds(n_basis_functions: int, method: str = "dhf") -> float:
    """Order-of-magnitude build-time estimate for one cell. See ``_DHF_SECONDS_PER_BF4``."""
    if method in ("pyscf", "openfermion"):
        # Measured 0.2-2.8 s across 7-36 basis functions; grows far more slowly.
        return 0.2 + 2.6 * (max(0, n_basis_functions - 7) / 29.0) ** 2
    return _DHF_SECONDS_PER_BF4 * float(n_basis_functions) ** 4

#: Signature of the underlying builder, so tests can substitute one.
#: (symbols, geometry, basis, charge, multiplicity, active_electrons,
#:  active_orbitals, mapping, load_data) -> (hamiltonian, n_qubits)
HamiltonianBuilder = Callable[..., tuple[Any, int]]


class HamiltonianBuildError(RuntimeError):
    """Building a molecular Hamiltonian failed, or disagreed with the prediction."""


#: Default magnitude below which a Pauli coefficient is treated as numerical zero.
#:
#: MEASURED JUSTIFICATION, from the Tier A sweep. Pyrazine at CAS(6,7) reported 2462
#: terms, of which 1816 had |c| <= 1e-6 -- pure numerical noise. Every other Tier A
#: molecule had ZERO terms below this threshold at every basis set. The cause is
#: pyrazine being the one molecule on an MMFF94 force-field geometry: integrals that
#: exact D2h symmetry forces to zero instead come out around 1e-10 and get kept. Its
#: real counts are 646 / 526 / 458, which puts it BELOW benzene rather than at four
#: times its cost -- the raw count inverted the ranking.
#:
#: THIS CUTOFF IS A DIAGNOSTIC, NOT A CORRECTION. An earlier version of this comment
#: claimed a wide margin around 1e-6; that was wrong, and the measured magnitude
#: distribution at CAS(6,7)/STO-3G shows why -- there is no gap to sit in:
#:
#:      decade        C2H4    C6H6   C4H4N2
#:      (1e-8,1e-7]      0       0     1300
#:      (1e-7,1e-6]      0       8      516
#:      (1e-6,1e-5]      0      40      184
#:      (1e-5,1e-4]      0      84       32
#:      (1e-4,1e-3]     44     236       60
#:
#: Consequences, all of which matter when reading a results table:
#:
#:  * C2H4 has nothing below 1e-4, so its count (462) is exactly reproducible.
#:  * C6H6 straddles the cutoff, so its filtered count is stable only to about
#:    +/-10 terms out of ~730 (8 and 16 noise terms were seen on two runs of the
#:    same cell). Under 2%, so conclusions drawn from it hold, but the number is
#:    not bit-reproducible and should not be quoted to the last digit.
#:  * C4H4N2's contamination SPANS the cutoff: 1816 terms fall below it, but a
#:    further ~184 sit in (1e-6,1e-5] and are plausibly the same symmetry-breaking
#:    residue. So its filtered 646 is still contaminated, and no choice of cutoff
#:    separates signal from noise cleanly here.
#:
#: The filter is therefore the right way to DETECT the defect -- 1816 sub-cutoff
#: terms against benzene's 8 is unambiguous -- but the fix for pyrazine is a
#: symmetric geometry, not a better threshold. Treat pyrazine's filtered counts as
#: an upper bound until that geometry is replaced.
DEFAULT_COEFFICIENT_CUTOFF: float = 1e-6


@dataclass(frozen=True)
class HamiltonianResult:
    """What one Hamiltonian build produced.

    Attributes:
        n_qubits: Qubits PennyLane actually used.
        n_terms: RAW Pauli term count, exactly as the backend returned it. Kept so
            nothing is silently discarded, but prefer ``n_terms_significant``:
            symmetry breaking in an approximate geometry inflates this by 3-4x.
        n_terms_significant: Terms with |coefficient| above ``coefficient_cutoff``.
            This is the number that reflects actual Hamiltonian complexity.
        coefficient_cutoff: The threshold used, recorded so a table is self-describing.
        build_seconds: Wall-clock time for the build, including the HF solve.
        coefficient_one_norm: Sum of |coefficient| over ALL terms, identity included.
            Beware: this is dominated by the frozen-core energy carried in the
            identity term -- for CH2S/CAS(2,2) it is 432.17, of which 431.35 is the
            identity. Ranking molecules by it ranks them by nuclear charge.
        core_energy_magnitude: |coefficient| of the identity term alone.
        coefficient_one_norm_core_free: The 1-norm excluding the identity. This is
            the quantity that actually bounds Trotter/LCU cost for the correlated
            part, and the one that responds to the basis set (it drops 35-45% from
            STO-3G to cc-pVDZ while the term count barely moves).
    """

    n_qubits: int
    n_terms: int
    build_seconds: float
    coefficient_one_norm: float | None = None
    n_terms_significant: int | None = None
    coefficient_cutoff: float = DEFAULT_COEFFICIENT_CUTOFF
    core_energy_magnitude: float | None = None
    coefficient_one_norm_core_free: float | None = None
    #: Which backend produced this. Comparing 1-norms across backends is not valid
    #: for molecules with degenerate frontier orbitals -- see BUILD_METHODS.
    method: str = "dhf"


def _pyscf_symmetry_builder(
    symbols: list[str],
    geometry: Any,
    basis: str,
    charge: int,
    multiplicity: int,
    active_electrons: int,
    active_orbitals: int,
    mapping: str,
    load_data: bool,
    method: str = "pyscf_symmetry",
) -> tuple[Any, int]:
    """Build via PySCF with SYMMETRY-ADAPTED orbitals, fixing the orbital gauge.

    WHY THIS BACKEND EXISTS. For a system with a degenerate open-shell manifold the
    Pauli term count produced by the other backends is not reproducible, because the
    SCF returns an arbitrary orbital basis from within the degenerate subspace. On
    Fe2S2 CAS(10,11) the same cell gave 5806-14026 significant terms across runs, a
    73% spread, while the SCF energy was identical to 5e-10 Ha -- the physics was
    fixed and only the representation moved.

    Requesting symmetry-adapted orbitals (``symmetry=True``) removes that freedom.
    Measured on the active-space ERIs, three runs each:

        STO-3G  plain        3241 / 3229 / 3221 nonzero      sym-adapted  1861 x3
        6-31G   plain        2309 / 2845 / 2541 nonzero      sym-adapted  1929 x3

    Exactly reproducible, and sparser -- the extra nonzeros in the plain case were
    symmetry-breaking artifacts, the same mechanism that inflated pyrazine's count.

    ``openfermionpyscf`` cannot pass ``symmetry=True``, which is why this goes to
    PySCF directly and assembles the qubit Hamiltonian through PennyLane's fermionic
    operator tools rather than through ``molecular_hamiltonian``.

    Jordan-Wigner only: the parity and Bravyi-Kitaev transforms would need their own
    mapping step here, and nothing in this phase uses them.
    """
    import numpy as np
    import pennylane as qml
    from pyscf import ao2mo, gto, mcscf, scf

    if mapping != "jordan_wigner":
        raise ValueError(
            f"the pyscf_symmetry backend implements Jordan-Wigner only, not {mapping!r}"
        )

    spin = multiplicity - 1
    molecule = gto.M(
        atom=[(s, tuple(float(x) for x in c)) for s, c in zip(symbols, geometry, strict=True)],
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Bohr",          # chem.geometry hands over Bohr
        cart=True,            # match PennyLane's Cartesian d convention
        symmetry=True,        # THE point of this backend
        verbose=0,
    )
    mean_field = scf.ROHF(molecule) if spin else scf.RHF(molecule)
    mean_field.max_cycle = 300
    mean_field.conv_tol = 1e-9
    mean_field.kernel()
    if not mean_field.converged:
        # DIIS stalls on the larger metal clusters: Fe4S4's high-spin reference
        # oscillates for 300 cycles without converging. Restarting a second-order
        # solver FROM THE STALLED DENSITY lands on that same solution and converges
        # it (E = -6569.0217 Ha, reproducible to 1e-11 across repeats), whereas a
        # second-order solve from the default guess finds a different, higher
        # stationary point -- the cubane's SCF has several, 0.1-0.5 Ha apart. So the
        # fallback deliberately inherits DIIS's trajectory rather than starting over,
        # and the choice is recorded here because it selects which determinant every
        # downstream number describes. Tier A and Fe2S2 converge under DIIS and never
        # reach this branch, so their published numbers are unaffected.
        second_order = (scf.ROHF(molecule) if spin else scf.RHF(molecule)).newton()
        second_order.max_cycle = 300
        second_order.conv_tol = 1e-9
        second_order.kernel(mean_field.mo_coeff, mean_field.mo_occ)
        if not second_order.converged:
            raise RuntimeError(
                f"SCF did not converge for this cell (charge={charge}, "
                f"mult={multiplicity}, basis={basis}), under DIIS or under a "
                f"second-order solver restarted from it; its Hamiltonian would be "
                f"built on an unconverged reference"
            )
        mean_field = second_order

    casci = mcscf.CASCI(mean_field, active_orbitals, active_electrons)
    one_body, core_energy = casci.get_h1eff()
    two_body = ao2mo.restore(1, casci.get_h2eff(), active_orbitals)
    two_body = np.transpose(two_body, _ERI_PERMUTATION)

    fermionic = qml.qchem.fermionic_observable(
        np.array([core_energy]), one_body, two_body
    )
    return qml.jordan_wigner(fermionic), 2 * active_orbitals


def _pennylane_builder(
    symbols: list[str],
    geometry: Any,
    basis: str,
    charge: int,
    multiplicity: int,
    active_electrons: int,
    active_orbitals: int,
    mapping: str,
    load_data: bool,
    method: str = "dhf",
) -> tuple[Any, int]:
    """The real builder: ``qml.qchem.molecular_hamiltonian``, imported at call time.

    ``method`` selects the electronic-structure backend -- see ``BUILD_METHODS``
    for the cost difference (which is the difference between seconds and a quarter
    of an hour on benzene) and for what is and is not comparable between them.
    Geometry must already be in BOHR (see chem.geometry).
    """
    import pennylane as qml

    return qml.qchem.molecular_hamiltonian(
        symbols,
        geometry,
        charge=charge,
        mult=multiplicity,
        basis=basis,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        mapping=mapping,
        method=method,
        load_data=load_data,
    )


def _summarise_terms(
    hamiltonian: Any, cutoff: float = DEFAULT_COEFFICIENT_CUTOFF
) -> dict[str, Any]:
    """Term counts and 1-norms, splitting out noise and the identity (core) term.

    Returns a dict with ``n_terms`` (raw), ``n_terms_significant``,
    ``one_norm``, ``core_energy`` and ``one_norm_core_free``. The last three are
    ``None`` when the backend does not expose coefficients.

    Tolerates PennyLane API variation: ``terms()`` first, degrading to a raw count
    alone rather than letting a representation change break a whole sweep.
    """
    coeffs = ops_list = None
    with contextlib.suppress(AttributeError, TypeError, ValueError):
        coeffs, ops_list = hamiltonian.terms()

    if coeffs is None or ops_list is None:
        for attr in ("ops", "operands"):
            seq = getattr(hamiltonian, attr, None)
            if seq is not None:
                return {
                    "n_terms": len(seq), "n_terms_significant": None, "one_norm": None,
                    "core_energy": None, "one_norm_core_free": None,
                }
        raise HamiltonianBuildError(
            f"could not count terms of a {type(hamiltonian).__name__}; PennyLane's "
            "operator API has changed and chem.hamiltonian._summarise_terms needs updating"
        )

    magnitudes = [abs(complex(c)) for c in coeffs]
    one_norm = float(sum(magnitudes))
    core = 0.0
    for magnitude, operator in zip(magnitudes, ops_list, strict=False):
        if _is_identity(operator):
            core += float(magnitude)
    return {
        "n_terms": len(ops_list),
        "n_terms_significant": int(sum(1 for m in magnitudes if m > cutoff)),
        "one_norm": one_norm,
        "core_energy": core,
        "one_norm_core_free": one_norm - core,
    }


def _is_identity(operator: Any) -> bool:
    """Whether a PennyLane operator is the identity, across naming conventions.

    The identity term carries the frozen-core energy, which is why it has to be
    separable from the rest of the 1-norm. Checked by class and by name so a
    PennyLane rename does not silently fold the core back in.
    """
    if getattr(operator, "name", None) == "Identity":
        return True
    try:
        import pennylane as qml

        return isinstance(operator, qml.Identity)
    except Exception:
        return False


def build_hamiltonian(
    cell: SweepCell,
    builder: HamiltonianBuilder | None = None,
    check_qubit_prediction: bool = True,
    method: str = "dhf",
    coefficient_cutoff: float = DEFAULT_COEFFICIENT_CUTOFF,
) -> HamiltonianResult:
    """Build the qubit Hamiltonian for one sweep cell.

    Args:
        cell: A runnable cell (``cell.runnable`` must be True).
        builder: Override the PennyLane call; used by tests.
        check_qubit_prediction: Raise if PennyLane's qubit count disagrees with
            ``cell.n_qubits``. Leave this on -- see the module docstring.
        method: Electronic-structure backend, one of ``BUILD_METHODS``. ``dhf`` is
            the no-extra-dependency default but is N^4 and impractical past ~20
            basis functions; ``pyscf`` needs the ``pyscf`` package.
        coefficient_cutoff: Magnitude below which a Pauli coefficient counts as
            numerical zero. See ``DEFAULT_COEFFICIENT_CUTOFF``.

    Raises:
        HamiltonianBuildError: The cell is not runnable, the build failed, or the
            realised qubit count contradicted the prediction.
    """
    if method not in BUILD_METHODS:
        raise HamiltonianBuildError(
            f"unknown method {method!r}; expected one of {BUILD_METHODS}"
        )
    if cell.molecule.multiplicity != 1 and method not in OPEN_SHELL_METHODS:
        raise HamiltonianBuildError(
            f"{cell.molecule.name} has multiplicity {cell.molecule.multiplicity}, and "
            f"the {method!r} backend does not support open-shell systems. Use "
            f"--method openfermion (needs the openfermion and openfermionpyscf "
            f"packages). See chem.hamiltonian.OPEN_SHELL_METHODS."
        )
    if not cell.runnable or cell.active_space is None:
        raise HamiltonianBuildError(
            f"cell {cell.cell_id()} is not runnable: {cell.skip_reason}"
        )

    space = cell.active_space
    molecule = cell.molecule
    symbols, geometry = molecule.geometry(unit="bohr")
    build = builder or (
        _pyscf_symmetry_builder if method == "pyscf_symmetry" else _pennylane_builder
    )

    # PennyLane names the mappings with the same strings as QubitMapping for JW and
    # BK; the parity variants are not separate options there, so they map onto
    # "parity" and the reduction is accounted for only in the predicted count.
    pl_mapping = {
        QubitMapping.JORDAN_WIGNER: "jordan_wigner",
        QubitMapping.PARITY: "parity",
        QubitMapping.PARITY_REDUCED: "parity",
        QubitMapping.BRAVYI_KITAEV: "bravyi_kitaev",
    }[space.mapping]

    start = time.time()
    try:
        hamiltonian, n_qubits = build(
            symbols,
            geometry,
            cell.basis,
            molecule.charge,
            molecule.multiplicity,
            space.active_electrons,
            space.active_orbitals,
            pl_mapping,
            molecule.requires_load_data,
            method,
        )
    except Exception as exc:
        hint = ""
        if isinstance(exc, ImportError):
            if method == "pyscf":
                hint = " -- install it with `uv pip install pyscf`, or use --method dhf"
            elif method == "openfermion":
                hint = (
                    " -- install it with `uv pip install openfermion openfermionpyscf`"
                )
        raise HamiltonianBuildError(
            f"building {cell.cell_id()} failed: {type(exc).__name__}: {exc}{hint}"
        ) from exc
    elapsed = time.time() - start

    if check_qubit_prediction and space.mapping is not QubitMapping.PARITY_REDUCED:
        predicted = space.n_qubits
        if n_qubits != predicted:
            raise HamiltonianBuildError(
                f"{cell.cell_id()}: predicted {predicted} qubits from "
                f"{space.label()} under {space.mapping.value}, but PennyLane built "
                f"{n_qubits}. The whole sweep is planned on these predictions, so this "
                f"is a planning bug (or a PennyLane convention change), not a result -- "
                f"re-run scripts/check_chem_basis.py."
            )

    summary = _summarise_terms(hamiltonian, coefficient_cutoff)
    return HamiltonianResult(
        n_qubits=n_qubits,
        n_terms=summary["n_terms"],
        build_seconds=elapsed,
        coefficient_one_norm=summary["one_norm"],
        n_terms_significant=summary["n_terms_significant"],
        coefficient_cutoff=coefficient_cutoff,
        core_energy_magnitude=summary["core_energy"],
        coefficient_one_norm_core_free=summary["one_norm_core_free"],
        method=method,
    )
