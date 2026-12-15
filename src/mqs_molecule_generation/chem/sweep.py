"""Enumerate the benchmark grid: molecule x basis set x qubit budget x active-space size.

A SECOND FINDING ABOUT THE AXES. The brief asks for the three axes to be varied
"orthogonally", but two of them are not independent: under any of the mappings in
``active_space``, the qubit count is a fixed function of the active orbital count
(``2 * n_orbitals``, or that minus 2). So "qubit budget" and "active-space size"
are the same dial expressed in different units, and a fully orthogonal grid over
both does not exist.

What IS orthogonal, and what this module builds:

  * ``basis`` -- genuinely independent. It changes the FULL space (how much
    correlation exists to capture, and the quality of the active orbitals) while
    leaving the active-space size free.
  * ``qubit_budget`` -- a CEILING on the register.
  * ``active_orbitals`` -- where inside that ceiling the run actually sits. The
    default policy fills the budget; passing explicit sizes sweeps below it.

So a cell is (molecule, basis, budget, active space), and the budget axis and
active-space axis are nested rather than crossed. Every cell records both the
budget it was generated under and the qubits it actually uses, so a result table
can be read either way without anyone having to remember the coupling.

Cells that cannot be built are not silently dropped -- they are returned with
``skip_reason`` set, so "benzene/cc-pVDZ has no 5-qubit cell" shows up in the
output as a stated fact rather than as a missing row.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from mqs_molecule_generation.chem.active_space import (
    ActiveSpace,
    ActiveSpaceError,
    ActiveSpacePolicy,
    QubitMapping,
    electrons_for_orbitals,
    largest_active_space_within,
)
from mqs_molecule_generation.chem.basis import (
    BASIS_ORDER,
    UntrustedBasisError,
    normalise_basis,
)
from mqs_molecule_generation.chem.molecules import MoleculeSpec

#: The brief's qubit budgets. Read as CEILINGS -- see active_space's module docstring
#: for why 5 and 15 are not reachable exactly under any mapping here.
DEFAULT_QUBIT_BUDGETS: tuple[int, ...] = (5, 10, 15)

#: The brief's basis-set axis, smallest first.
DEFAULT_BASIS_SETS: tuple[str, ...] = BASIS_ORDER


@dataclass(frozen=True)
class SweepCell:
    """One benchmark cell: a molecule in a basis at an active space, plus its cost.

    Attributes:
        molecule: The molecule.
        basis: Normalised basis-set name.
        qubit_budget: The ceiling this cell was generated under (5/10/15), NOT
            necessarily the qubits used.
        active_space: The chosen active space, or None if the cell is unbuildable.
        n_spatial_orbitals_full: Full-space spatial orbitals in this basis.
        n_spin_orbitals_full: Full-space spin orbitals = full-space JW qubits.
        skip_reason: Why this cell cannot be built, if it cannot.
    """

    molecule: MoleculeSpec
    basis: str
    qubit_budget: int
    active_space: ActiveSpace | None
    n_spatial_orbitals_full: int
    n_spin_orbitals_full: int
    skip_reason: str | None = None

    @property
    def runnable(self) -> bool:
        return self.active_space is not None and self.skip_reason is None

    @property
    def n_qubits(self) -> int | None:
        """Qubits this cell actually uses (may be below its budget)."""
        return None if self.active_space is None else self.active_space.n_qubits

    @property
    def is_full_space(self) -> bool:
        """True when the active space is the whole space, so no correlation is dropped."""
        if self.active_space is None:
            return False
        return self.active_space.is_full_space(
            self.molecule.n_electrons, self.n_spatial_orbitals_full
        )

    @property
    def is_degenerate(self) -> bool:
        """True when the active space holds one determinant (energy = the reference).

        Passes the molecule's multiplicity, so a high-spin space with every active
        orbital singly occupied is correctly reported as uncorrelated.
        """
        return self.active_space is not None and self.active_space.is_degenerate_for(
            self.molecule.multiplicity
        )

    def cell_id(self) -> str:
        """Stable identifier used for result filenames."""
        space = self.active_space.label().replace(",", "-") if self.active_space else "none"
        return f"{self.molecule.name}_{self.basis}_budget{self.qubit_budget}_{space}"

    #: Longest skip reason printed in the plan table. The full text is always kept in
    #: ``skip_reason`` and written to the JSON and CSV -- this only keeps a grid of 60+
    #: cells readable when one reason repeats for every basis/budget combination.
    MAX_REASON_IN_TABLE: ClassVar[int] = 96

    def describe(self) -> str:
        if not self.runnable:
            reason = self.skip_reason or "unknown"
            if len(reason) > self.MAX_REASON_IN_TABLE:
                reason = reason[: self.MAX_REASON_IN_TABLE - 4].rstrip() + " [...]"
            return (
                f"{self.molecule.name:7s} {self.basis:8s} budget<={self.qubit_budget:2d}  "
                f"SKIPPED: {reason}"
            )
        space = self.active_space
        assert space is not None
        flags = ""
        if self.is_full_space:
            flags += " (full space)"
        if self.is_degenerate:
            flags += " (DEGENERATE: 1 determinant, energy = HF)"
        return (
            f"{self.molecule.name:7s} {self.basis:8s} budget<={self.qubit_budget:2d}  "
            f"{space.label():12s} -> {space.n_qubits:2d} qubits  "
            f"(full space: {self.n_spin_orbitals_full} spin orbitals){flags}"
        )


def enumerate_sweep(
    molecules: tuple[MoleculeSpec, ...] | list[MoleculeSpec],
    bases: tuple[str, ...] | list[str] = DEFAULT_BASIS_SETS,
    qubit_budgets: tuple[int, ...] | list[int] = DEFAULT_QUBIT_BUDGETS,
    mapping: QubitMapping | str = QubitMapping.JORDAN_WIGNER,
    active_orbital_sizes: tuple[int, ...] | list[int] | None = None,
    include_skipped: bool = True,
    policy: ActiveSpacePolicy | str = ActiveSpacePolicy.BALANCED_FRONTIER,
) -> list[SweepCell]:
    """Build every cell of the grid.

    Args:
        molecules: Molecules to sweep (e.g. ``molecules_in_tier(Tier.A_SMALL_ORGANICS)``).
        bases: Basis-set axis.
        qubit_budgets: Qubit ceilings.
        mapping: Fermion-to-qubit mapping, which fixes the qubits-per-orbital rate.
        active_orbital_sizes: Explicit active-space sizes to try within each budget.
            ``None`` (default) uses the fill-the-budget policy, giving one cell per
            (molecule, basis, budget). Passing e.g. ``(2, 4, 5)`` sweeps the
            active-space axis inside each budget, skipping sizes that exceed it.
        include_skipped: Keep unbuildable cells (with ``skip_reason``) in the result.
        policy: How electrons are placed in the active orbitals. The default
            balanced-frontier policy is the only one that captures correlation;
            see ``ActiveSpacePolicy``.

    Returns:
        Cells in a deterministic order: molecule, then basis, then budget, then
        active-space size. Deterministic order matters because result filenames and
        any resumed run depend on it.
    """
    mapping = QubitMapping(mapping)
    policy = ActiveSpacePolicy(policy)
    cells: list[SweepCell] = []

    for molecule in molecules:
        for basis_raw in bases:
            basis = normalise_basis(basis_raw)
            try:
                n_spatial = molecule.n_spatial_orbitals(basis)
            except UntrustedBasisError as exc:
                # One (basis, element) pair whose data is wrong in this PennyLane
                # version -- a per-cell fact, not a bad request, so it is skipped with
                # the reason rather than aborting the sweep. Fe is fine at STO-3G and
                # 6-31G and broken only at cc-pVDZ, and the rest of the grid is still
                # worth planning.
                for budget in qubit_budgets:
                    cell = SweepCell(
                        molecule=molecule, basis=basis, qubit_budget=budget,
                        active_space=None, n_spatial_orbitals_full=0,
                        n_spin_orbitals_full=0, skip_reason=str(exc),
                    )
                    if include_skipped:
                        cells.append(cell)
                continue
            n_spin = 2 * n_spatial
            n_electrons = molecule.n_electrons

            for budget in qubit_budgets:
                base = SweepCell(
                    molecule=molecule,
                    basis=basis,
                    qubit_budget=budget,
                    active_space=None,
                    n_spatial_orbitals_full=n_spatial,
                    n_spin_orbitals_full=n_spin,
                )

                # A molecule carrying an explicit active space uses exactly that: the
                # balanced-frontier policy selects frontier orbitals by energy order,
                # which for a transition-metal centre can miss the d manifold the
                # system is about. Tier B must not be auto-selected for.
                required = molecule.required_active_space
                if required is not None:
                    electrons, orbitals = required
                    cell = _cell_for_required_space(
                        base, electrons, orbitals, budget, n_electrons, n_spatial,
                        mapping, molecule.multiplicity,
                    )
                    if cell.runnable or include_skipped:
                        cells.append(cell)
                    continue

                if active_orbital_sizes is None:
                    space = largest_active_space_within(
                        budget, n_electrons, n_spatial, mapping,
                        molecule.multiplicity, policy,
                    )
                    if space is None:
                        reason = (
                            f"no valid active space fits {budget} qubits under "
                            f"{mapping.value} for {n_electrons} electrons in "
                            f"{n_spatial} orbitals"
                        )
                        if n_electrons <= 2:
                            reason += (
                                f"; with only {n_electrons} electrons there is no frozen "
                                f"core, so the backend would ignore any truncation and "
                                f"build the full {2 * n_spatial}-qubit space "
                                f"(see chem.active_space."
                                f"BACKEND_IGNORES_TRUNCATION_WITHOUT_CORE)"
                            )
                        cell = replace(base, skip_reason=reason)
                    else:
                        cell = replace(base, active_space=space)
                    if cell.runnable or include_skipped:
                        cells.append(cell)
                    continue

                for size in active_orbital_sizes:
                    cell = _cell_for_explicit_size(
                        base, size, budget, n_electrons, n_spatial,
                        mapping, molecule.multiplicity, policy,
                    )
                    if cell.runnable or include_skipped:
                        cells.append(cell)

    return cells


def _cell_for_required_space(
    base: SweepCell,
    electrons: int,
    orbitals: int,
    budget: int,
    n_electrons: int,
    n_spatial: int,
    mapping: QubitMapping,
    multiplicity: int,
) -> SweepCell:
    """One cell for a molecule's explicitly declared active space.

    Unlike the policy-driven paths this does NOT adjust the request: a stated active
    space is a chemistry decision, so if it does not fit, the cell is skipped with
    the reason rather than silently shrunk to something that does.
    """
    try:
        space = ActiveSpace(electrons, orbitals, mapping)
        space.validate(n_electrons, n_spatial, multiplicity)
    except ActiveSpaceError as exc:
        return replace(base, skip_reason=f"declared active space is invalid: {exc}")
    if space.n_qubits > budget:
        return replace(
            base,
            skip_reason=(
                f"declared {space.label()} needs {space.n_qubits} qubits, over the "
                f"{budget}-qubit budget (the active space is not adjusted to fit, "
                f"since it was chosen deliberately)"
            ),
        )
    return replace(base, active_space=space)


def _cell_for_explicit_size(
    base: SweepCell,
    size: int,
    budget: int,
    n_electrons: int,
    n_spatial: int,
    mapping: QubitMapping,
    multiplicity: int,
    policy: ActiveSpacePolicy,
) -> SweepCell:
    """One cell for an explicitly requested active-orbital count."""
    if size > n_spatial:
        return replace(
            base,
            skip_reason=f"{size} active orbitals requested but the basis provides {n_spatial}",
        )
    electrons = electrons_for_orbitals(size, n_electrons, policy, n_spatial)
    if electrons < 1:
        return replace(
            base,
            skip_reason=(
                f"no valid electron count for {size} active orbitals: the frozen core "
                f"for {n_electrons} electrons would not fit in {n_spatial} orbitals"
            ),
        )
    try:
        space = ActiveSpace(electrons, size, mapping)
        space.validate(n_electrons, n_spatial, multiplicity)
    except ActiveSpaceError as exc:
        return replace(base, skip_reason=str(exc))
    if space.n_qubits > budget:
        return replace(
            base,
            skip_reason=(
                f"CAS({electrons},{size}) needs {space.n_qubits} qubits, over the "
                f"{budget}-qubit budget"
            ),
        )
    return replace(base, active_space=space)


def summarise(cells: list[SweepCell]) -> str:
    """A human-readable table of the grid, runnable cells and skips together."""
    lines = [c.describe() for c in cells]
    n_run = sum(1 for c in cells if c.runnable)
    lines.append(f"\n{n_run}/{len(cells)} cells runnable")
    # Distinct skip reasons in full, once each -- the table above truncates them, and
    # one reason typically repeats across every basis/budget pair of a molecule.
    reasons = sorted({c.skip_reason for c in cells if not c.runnable and c.skip_reason})
    if reasons:
        lines.append(f"\n{len(reasons)} distinct skip reason(s):")
        lines.extend(f"  - {reason}" for reason in reasons)
    degenerate = sorted({c.cell_id() for c in cells if c.runnable and c.is_degenerate})
    if degenerate:
        lines.append(
            f"{len(degenerate)} runnable cell(s) have a DEGENERATE active space (one "
            f"determinant, so their energy is just Hartree-Fock): {', '.join(degenerate)}"
        )
    needs_network = sorted(
        {c.molecule.name for c in cells if c.runnable and c.molecule.requires_load_data}
    )
    if needs_network:
        lines.append(
            f"needs PennyLane load_data=True (basis-set-exchange + network): "
            f"{', '.join(needs_network)}"
        )
    return "\n".join(lines)
