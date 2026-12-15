"""The PennyLane boundary: argument translation, the prediction cross-check, term counting.

Almost everything here runs against a FAKE builder, which is the point of isolating
the PennyLane call in one function: the surrounding logic is testable without the
optional dependency and without paying for Hartree-Fock. The tests that do need
real PennyLane are marked ``slow`` so the default suite stays fast, matching the
repo's existing convention.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from mqs_molecule_generation.chem.active_space import QubitMapping
from mqs_molecule_generation.chem.hamiltonian import (
    BUILD_METHODS,
    DEFAULT_COEFFICIENT_CUTOFF,
    HamiltonianBuildError,
    _summarise_terms,
    build_hamiltonian,
    estimate_build_seconds,
)
from mqs_molecule_generation.chem.molecules import get_molecule
from mqs_molecule_generation.chem.sweep import enumerate_sweep


class FakeHamiltonian:
    """Minimal stand-in exposing PennyLane's ``terms()`` contract."""

    def __init__(self, n_terms: int = 3, coeffs: list[float] | None = None) -> None:
        self._coeffs = coeffs if coeffs is not None else [1.0] * n_terms
        self._ops = [object() for _ in self._coeffs]

    def terms(self) -> tuple[list[float], list[Any]]:
        return self._coeffs, self._ops


def fake_builder(n_qubits: int | None = None, n_terms: int = 3, record: dict | None = None):
    """A builder that records its arguments and returns a controllable result."""

    def build(
        symbols, geometry, basis, charge, multiplicity,
        active_electrons, active_orbitals, mapping, load_data, method="dhf",
    ):
        if record is not None:
            record.update(
                symbols=symbols, geometry=geometry, basis=basis, charge=charge,
                multiplicity=multiplicity, active_electrons=active_electrons,
                active_orbitals=active_orbitals, mapping=mapping, load_data=load_data,
                method=method,
            )
        qubits = n_qubits if n_qubits is not None else 2 * active_orbitals
        return FakeHamiltonian(n_terms), qubits

    return build


def one_cell(molecule: str = "H2O", basis: str = "sto-3g", budget: int = 10):
    cells = enumerate_sweep([get_molecule(molecule)], bases=[basis], qubit_budgets=[budget])
    return cells[0]


# ------------------------------------------------------------------- argument handoff


def test_cell_parameters_reach_the_builder() -> None:
    record: dict = {}
    cell = one_cell()
    build_hamiltonian(cell, builder=fake_builder(record=record))
    assert cell.active_space is not None
    assert record["basis"] == "sto-3g"
    assert record["charge"] == 0
    assert record["multiplicity"] == 1
    assert record["active_electrons"] == cell.active_space.active_electrons
    assert record["active_orbitals"] == cell.active_space.active_orbitals
    assert record["symbols"] == ["O", "H", "H"]


def test_geometry_is_passed_in_bohr() -> None:
    """PennyLane's qchem default unit. Angstrom would shrink every bond by 1.89."""
    record: dict = {}
    build_hamiltonian(one_cell("H2"), builder=fake_builder(record=record))
    import numpy as np

    separation = float(np.linalg.norm(record["geometry"][0] - record["geometry"][1]))
    assert separation == pytest.approx(1.4, abs=0.01)


def test_load_data_flag_follows_the_molecule() -> None:
    """Only sulfur-containing CH2S needs the download."""
    record: dict = {}
    build_hamiltonian(one_cell("CH2S"), builder=fake_builder(record=record))
    assert record["load_data"] is True

    record.clear()
    build_hamiltonian(one_cell("H2O"), builder=fake_builder(record=record))
    assert record["load_data"] is False


@pytest.mark.parametrize(
    "mapping,expected",
    [
        (QubitMapping.JORDAN_WIGNER, "jordan_wigner"),
        (QubitMapping.PARITY, "parity"),
        (QubitMapping.BRAVYI_KITAEV, "bravyi_kitaev"),
        (QubitMapping.PARITY_REDUCED, "parity"),
    ],
)
def test_mapping_names_are_translated(mapping: QubitMapping, expected: str) -> None:
    """PARITY_REDUCED has no PennyLane equivalent and must degrade to 'parity'."""
    record: dict = {}
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[10], mapping=mapping
    )
    build_hamiltonian(cells[0], builder=fake_builder(record=record))
    assert record["mapping"] == expected


# --------------------------------------------------------------- the prediction check


def test_matching_qubit_count_passes() -> None:
    cell = one_cell()
    assert cell.active_space is not None
    result = build_hamiltonian(
        cell, builder=fake_builder(n_qubits=cell.active_space.n_qubits)
    )
    assert result.n_qubits == cell.active_space.n_qubits


def test_mismatched_qubit_count_raises() -> None:
    """The check that protects every planned cell in the sweep."""
    with pytest.raises(HamiltonianBuildError, match="planning bug"):
        build_hamiltonian(one_cell(), builder=fake_builder(n_qubits=99))


def test_mismatch_message_names_both_numbers() -> None:
    with pytest.raises(HamiltonianBuildError) as excinfo:
        build_hamiltonian(one_cell(), builder=fake_builder(n_qubits=99))
    message = str(excinfo.value)
    assert "predicted 10" in message and "built 99" in message
    assert "check_chem_basis" in message


def test_prediction_check_can_be_disabled() -> None:
    result = build_hamiltonian(
        one_cell(), builder=fake_builder(n_qubits=99), check_qubit_prediction=False
    )
    assert result.n_qubits == 99


def test_parity_reduced_skips_the_check() -> None:
    """PennyLane returns the unreduced count, so comparing would always fail."""
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[10],
        mapping=QubitMapping.PARITY_REDUCED,
    )
    cell = cells[0]
    assert cell.active_space is not None
    unreduced = 2 * cell.active_space.active_orbitals
    result = build_hamiltonian(cell, builder=fake_builder(n_qubits=unreduced))
    assert result.n_qubits == unreduced
    assert cell.active_space.n_qubits == unreduced - 2


# ------------------------------------------------------------------------ error paths


def test_unrunnable_cell_refuses() -> None:
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[5], active_orbital_sizes=[5]
    )
    with pytest.raises(HamiltonianBuildError, match="not runnable"):
        build_hamiltonian(cells[0], builder=fake_builder())


def test_builder_failure_is_wrapped_with_the_cell_id() -> None:
    def exploding(*args, **kwargs):
        raise RuntimeError("HF did not converge")

    with pytest.raises(HamiltonianBuildError) as excinfo:
        build_hamiltonian(one_cell(), builder=exploding)
    message = str(excinfo.value)
    assert "H2O_sto-3g_budget10" in message
    assert "HF did not converge" in message


# -------------------------------------------------------------------- term accounting


def test_term_count_and_one_norm() -> None:
    summary = _summarise_terms(FakeHamiltonian(coeffs=[1.0, -2.0, 0.5]))
    assert summary["n_terms"] == 3
    assert summary["one_norm"] == pytest.approx(3.5)


def test_term_counting_degrades_when_terms_is_unavailable() -> None:
    """A PennyLane operator-API change should cost the 1-norm, not the whole sweep."""

    class OpsOnly:
        ops: ClassVar[list[object]] = [object(), object()]

    summary = _summarise_terms(OpsOnly())
    assert summary["n_terms"] == 2
    assert summary["one_norm"] is None
    assert summary["n_terms_significant"] is None


def test_uncountable_hamiltonian_raises_a_clear_message() -> None:
    with pytest.raises(HamiltonianBuildError, match="operator API has changed"):
        _summarise_terms(object())


# ------------------------------------------------- noise filtering and the core term


class FakeIdentity:
    """Stands in for qml.Identity, which carries the frozen-core energy."""

    name = "Identity"


def test_noise_terms_are_excluded_from_the_significant_count() -> None:
    """The pyrazine defect in miniature: tiny coefficients inflate the raw count."""
    h = FakeHamiltonian(coeffs=[1.0, 0.5, 1e-10, 1e-12, 1e-9])
    summary = _summarise_terms(h)
    assert summary["n_terms"] == 5
    assert summary["n_terms_significant"] == 2


def test_cutoff_is_configurable() -> None:
    h = FakeHamiltonian(coeffs=[1.0, 1e-4, 1e-8])
    assert _summarise_terms(h, cutoff=1e-6)["n_terms_significant"] == 2
    assert _summarise_terms(h, cutoff=1e-3)["n_terms_significant"] == 1


def test_default_cutoff_value() -> None:
    """1e-6, and a 1e-3 coefficient is always kept.

    NOT a claim that the cutoff sits on a gap -- it does not. See
    DEFAULT_COEFFICIENT_CUTOFF for the measured distribution: benzene straddles the
    boundary, so its filtered count is reproducible only to about +/-10 terms.
    """
    assert DEFAULT_COEFFICIENT_CUTOFF == 1e-6
    assert _summarise_terms(FakeHamiltonian(coeffs=[1e-3]))["n_terms_significant"] == 1


def test_counts_near_the_cutoff_are_boundary_sensitive() -> None:
    """Documents the instability rather than pretending it away."""
    straddling = FakeHamiltonian(coeffs=[1.0, 9e-7, 2e-6])
    assert _summarise_terms(straddling, cutoff=1e-6)["n_terms_significant"] == 2
    assert _summarise_terms(straddling, cutoff=5e-6)["n_terms_significant"] == 1


def test_identity_is_split_out_of_the_one_norm() -> None:
    """Reproduces the CH2S shape: a huge core term swamping a small active part."""

    class WithCore:
        def terms(self):
            return [431.35, 0.5, -0.33], [FakeIdentity(), object(), object()]

    summary = _summarise_terms(WithCore())
    assert summary["one_norm"] == pytest.approx(432.18)
    assert summary["core_energy"] == pytest.approx(431.35)
    assert summary["one_norm_core_free"] == pytest.approx(0.83)


def test_core_free_norm_equals_full_norm_when_there_is_no_identity() -> None:
    summary = _summarise_terms(FakeHamiltonian(coeffs=[1.0, 2.0]))
    assert summary["core_energy"] == pytest.approx(0.0)
    assert summary["one_norm_core_free"] == pytest.approx(summary["one_norm"])


def test_build_result_carries_the_new_fields() -> None:
    result = build_hamiltonian(one_cell(), builder=fake_builder())
    assert result.n_terms_significant is not None
    assert result.coefficient_cutoff == DEFAULT_COEFFICIENT_CUTOFF
    assert result.coefficient_one_norm_core_free is not None


@pytest.mark.slow
def test_registry_pyrazine_is_now_clean() -> None:
    """Pyrazine's noise is fixed AT SOURCE by symmetrising its geometry.

    It used to report 2462 raw terms at CAS(6,7)/STO-3G with 1816 below the cutoff.
    With exact D2h imposed (a 0.0001 A change) it reports 462 with none below. The
    raw-vs-symmetrised comparison lives in
    test_chem_geometry.py::test_symmetrization_collapses_pyrazines_noise_terms; this
    pins the state the registry actually ships.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    cell = one_cell("C4H4N2", "sto-3g", 15)
    result = build_hamiltonian(cell, method="pyscf")
    assert result.n_terms == 462
    assert result.n_terms_significant == 462, "no sub-cutoff terms should remain"


@pytest.mark.slow
def test_symmetric_non_degenerate_molecules_agree_on_term_count() -> None:
    """Pyrazine and ethylene -- both D2h, neither with degenerate frontier orbitals --
    give IDENTICAL counts at the same active space, while benzene gives more.

    Observation, not a law: 5 molecules is too few to generalise from. But it does rule
    out molecular size and electron count as the driver (pyrazine has 42 electrons and
    10 atoms against ethylene's 16 and 6), and it is consistent with the earlier NH3
    result, where a degenerate frontier set produced by far the densest Hamiltonian.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    counts = {
        name: build_hamiltonian(one_cell(name, "sto-3g", 15), method="pyscf").n_terms
        for name in ("C4H4N2", "C2H4", "C6H6")
    }
    assert counts["C4H4N2"] == counts["C2H4"] == 462, counts
    assert counts["C6H6"] > counts["C2H4"], counts


@pytest.mark.slow
def test_real_core_term_dominates_the_raw_one_norm() -> None:
    """CH2S/CAS(2,2): 432 total, of which over 99% is the frozen core."""
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    cell = one_cell("CH2S", "sto-3g", 5)
    result = build_hamiltonian(cell, method="pyscf")
    assert result.coefficient_one_norm is not None
    assert result.core_energy_magnitude is not None
    assert result.coefficient_one_norm_core_free is not None
    assert result.core_energy_magnitude / result.coefficient_one_norm > 0.99
    assert result.coefficient_one_norm_core_free < 2.0


def test_result_records_build_time() -> None:
    result = build_hamiltonian(one_cell(), builder=fake_builder())
    assert result.build_seconds >= 0.0


# ------------------------------------------------------------- against real PennyLane


@pytest.mark.slow
def test_real_pennylane_agrees_with_the_predicted_qubit_count() -> None:
    """The cross-check that validates chem.basis end to end.

    If this fails, the predicted register sizes the sweep is planned on disagree
    with the library actually building the Hamiltonians.
    """
    pytest.importorskip("pennylane")
    for budget in (5, 10):
        cell = one_cell("H2O", "sto-3g", budget)
        assert cell.active_space is not None
        result = build_hamiltonian(cell)  # raises on mismatch
        assert result.n_qubits == cell.active_space.n_qubits
        assert result.n_terms > 0


@pytest.mark.slow
def test_real_h2_sto3g_is_four_qubits_and_fifteen_terms() -> None:
    """H2/STO-3G is the one case with a widely known answer: 4 qubits, 15 Pauli terms."""
    pytest.importorskip("pennylane")
    cell = one_cell("H2", "sto-3g", 10)
    result = build_hamiltonian(cell)
    assert result.n_qubits == 4
    assert result.n_terms == 15


@pytest.mark.slow
def test_real_larger_active_space_has_more_terms() -> None:
    """Term count must grow with the active space -- the resource trend being measured."""
    pytest.importorskip("pennylane")
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[30],
        active_orbital_sizes=[2, 3, 4],
    )
    counts = [build_hamiltonian(c).n_terms for c in cells if c.runnable]
    assert counts == sorted(counts)
    assert len(set(counts)) == len(counts)


# ------------------------------------------------------------------- backend selection


def test_method_reaches_the_builder_and_is_recorded() -> None:
    record: dict = {}
    result = build_hamiltonian(one_cell(), builder=fake_builder(record=record), method="pyscf")
    assert record["method"] == "pyscf"
    assert result.method == "pyscf"


def test_default_method_is_dhf() -> None:
    """dhf needs no extra package, so it stays the default despite being slower."""
    record: dict = {}
    result = build_hamiltonian(one_cell(), builder=fake_builder(record=record))
    assert record["method"] == "dhf"
    assert result.method == "dhf"


def test_unknown_method_rejected() -> None:
    with pytest.raises(HamiltonianBuildError, match="unknown method"):
        build_hamiltonian(one_cell(), builder=fake_builder(), method="hartree-fock-by-hand")


def test_missing_pyscf_gets_an_actionable_hint() -> None:
    def no_pyscf(*args, **kwargs):
        raise ImportError("No module named 'pyscf'")

    with pytest.raises(HamiltonianBuildError, match="uv pip install pyscf"):
        build_hamiltonian(one_cell(), builder=no_pyscf, method="pyscf")


@pytest.mark.parametrize("method", BUILD_METHODS)
def test_cost_estimate_grows_with_the_basis(method: str) -> None:
    assert estimate_build_seconds(36, method) > estimate_build_seconds(7, method)


def test_dhf_cost_estimate_flags_benzene_as_slow() -> None:
    """The estimate exists to make the 15-minute cell visible in --plan-only.

    Anchored on the measured values: ~36 s at 16 basis functions (CH2S), scaling
    as N^4, which puts benzene's 36 basis functions in the 10-30 minute range.
    """
    assert estimate_build_seconds(16, "dhf") == pytest.approx(36.0, rel=0.01)
    benzene = estimate_build_seconds(36, "dhf")
    assert 600 < benzene < 1800, benzene


def test_pyscf_cost_estimate_stays_in_seconds() -> None:
    assert estimate_build_seconds(36, "pyscf") < 10.0


@pytest.mark.slow
def test_real_backends_agree_on_qubits_and_terms() -> None:
    """VERIFIED EQUIVALENCE: the two backends must not disagree on the counts.

    They are allowed to differ on the coefficient 1-norm (active-space selection
    under orbital degeneracy), which is why ResourceReport records the method.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    for molecule, budget in [("H2", 10), ("H2O", 10), ("H2O", 15)]:
        cell = one_cell(molecule, "sto-3g", budget)
        dhf = build_hamiltonian(cell, method="dhf")
        pyscf = build_hamiltonian(cell, method="pyscf")
        assert dhf.n_qubits == pyscf.n_qubits, molecule
        assert dhf.n_terms == pyscf.n_terms, molecule


@pytest.mark.slow
def test_pyscf_is_dramatically_faster_on_benzene() -> None:
    """The reason the flag exists: ~15 min under dhf, seconds under pyscf."""
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    cell = one_cell("C6H6", "sto-3g", 15)
    result = build_hamiltonian(cell, method="pyscf")
    assert result.n_qubits == 14
    assert result.build_seconds < 120, result.build_seconds
