"""One JSON-serialisable record per benchmark cell: what was asked, what it cost.

A report is deliberately verbose about the DIFFERENCE between what was requested
and what happened -- ``qubit_budget`` (the ceiling) next to ``n_qubits``
(realised), the active space next to the full space it was carved out of, the
geometry provenance next to the energy. Every one of those pairs is somewhere a
result table could otherwise imply something untrue: a "15-qubit benzene run" that
used 14 qubits and 2.8% of the correlation available at cc-pVDZ, on a force-field
geometry.

Following the project's existing convention, the file name carries the run
metadata (``cell_id``) rather than relying on directory layout for traceability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mqs_molecule_generation.chem.hamiltonian import HamiltonianResult
from mqs_molecule_generation.chem.sweep import SweepCell


@dataclass(frozen=True)
class ResourceReport:
    """Everything one cell produced, flat enough to load straight into a dataframe."""

    # --- what was asked for ---
    cell_id: str
    molecule: str
    formula: str
    tier: str
    top20_rank: int | None
    basis: str
    qubit_budget: int
    mapping: str
    # --- the molecule itself ---
    n_atoms: int
    n_electrons: int
    charge: int
    multiplicity: int
    geometry_provenance: str
    in_pennylane_datasets: bool
    requires_load_data: bool
    # --- the space ---
    n_spatial_orbitals_full: int
    n_spin_orbitals_full: int
    active_electrons: int | None
    active_orbitals: int | None
    is_full_space: bool
    #: True when the active space holds a single determinant, so the cell's energy
    #: is just Hartree-Fock. Its qubit/term counts are still valid resource data.
    is_degenerate_active_space: bool
    #: Fraction of the full spin-orbital space actually correlated. The honest
    #: companion to any energy from a truncated active space.
    active_space_fraction: float | None
    # --- what it cost ---
    n_qubits: int | None
    n_terms: int | None
    #: Terms above ``coefficient_cutoff``. PREFER THIS over n_terms: the raw count
    #: is inflated 3-4x by symmetry-breaking noise on approximate geometries.
    n_terms_significant: int | None
    coefficient_cutoff: float | None
    build_seconds: float | None
    #: Raw 1-norm, identity included. Dominated by the frozen-core energy, so it
    #: ranks molecules by nuclear charge rather than by difficulty. Use the
    #: core-free value below for anything cost-related.
    coefficient_one_norm: float | None
    core_energy_magnitude: float | None
    coefficient_one_norm_core_free: float | None
    #: Electronic-structure backend that produced this row ("dhf" or "pyscf"), or
    #: None if nothing was built. Recorded because the two are NOT interchangeable
    #: for coefficient_one_norm on molecules with degenerate frontier orbitals
    #: (NH3, benzene) -- see chem.hamiltonian.BUILD_METHODS. Qubit and term counts
    #: have been verified identical between them.
    method: str | None
    # --- provenance of the run ---
    skip_reason: str | None = None
    pennylane_version: str | None = None
    notes: str = ""

    @classmethod
    def from_cell(
        cls,
        cell: SweepCell,
        result: HamiltonianResult | None = None,
        pennylane_version: str | None = None,
    ) -> ResourceReport:
        space = cell.active_space
        fraction = None
        if space is not None and cell.n_spin_orbitals_full:
            fraction = (2 * space.active_orbitals) / cell.n_spin_orbitals_full
        return cls(
            cell_id=cell.cell_id(),
            molecule=cell.molecule.name,
            formula=cell.molecule.formula,
            tier=cell.molecule.tier.value,
            top20_rank=cell.molecule.top20_rank,
            basis=cell.basis,
            qubit_budget=cell.qubit_budget,
            mapping=(space.mapping.value if space else "n/a"),
            n_atoms=cell.molecule.n_atoms,
            n_electrons=cell.molecule.n_electrons,
            charge=cell.molecule.charge,
            multiplicity=cell.molecule.multiplicity,
            geometry_provenance=cell.molecule.geometry_provenance.value,
            in_pennylane_datasets=cell.molecule.in_pennylane_datasets,
            requires_load_data=cell.molecule.requires_load_data,
            n_spatial_orbitals_full=cell.n_spatial_orbitals_full,
            n_spin_orbitals_full=cell.n_spin_orbitals_full,
            active_electrons=(space.active_electrons if space else None),
            active_orbitals=(space.active_orbitals if space else None),
            is_full_space=cell.is_full_space,
            is_degenerate_active_space=cell.is_degenerate,
            active_space_fraction=fraction,
            n_qubits=(result.n_qubits if result else cell.n_qubits),
            n_terms=(result.n_terms if result else None),
            build_seconds=(result.build_seconds if result else None),
            coefficient_one_norm=(result.coefficient_one_norm if result else None),
            n_terms_significant=(result.n_terms_significant if result else None),
            coefficient_cutoff=(result.coefficient_cutoff if result else None),
            core_energy_magnitude=(result.core_energy_magnitude if result else None),
            coefficient_one_norm_core_free=(
                result.coefficient_one_norm_core_free if result else None
            ),
            method=(result.method if result else None),
            skip_reason=cell.skip_reason,
            pennylane_version=pennylane_version,
            notes=cell.molecule.notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, output_dir: Path) -> Path:
        """Write to ``<output_dir>/<cell_id>.json`` and return the path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{self.cell_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


def write_table(reports: list[ResourceReport], path: Path) -> Path:
    """Write every report as one CSV, for reading the sweep as a table.

    Written with the stdlib rather than pandas: pandas is only in the ``storage``
    extra, and a resource table should not be the thing that forces it.
    """
    import csv

    if not reports:
        raise ValueError("no reports to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(reports[0].to_dict().keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            writer.writerow(report.to_dict())
    return path
