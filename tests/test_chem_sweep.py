"""Grid enumeration: budget nesting, skip reporting, determinism."""

from __future__ import annotations

import pytest

from mqs_molecule_generation.chem.active_space import ActiveSpacePolicy, QubitMapping
from mqs_molecule_generation.chem.molecules import TIER_A, get_molecule
from mqs_molecule_generation.chem.sweep import (
    DEFAULT_BASIS_SETS,
    DEFAULT_QUBIT_BUDGETS,
    enumerate_sweep,
    summarise,
)


def test_default_grid_size() -> None:
    """One cell per (molecule, basis, budget) under the fill-the-budget default."""
    cells = enumerate_sweep(TIER_A)
    assert len(cells) == len(TIER_A) * len(DEFAULT_BASIS_SETS) * len(DEFAULT_QUBIT_BUDGETS)
    assert len(cells) == 7 * 3 * 3 == 63


def test_only_h2_in_a_non_minimal_basis_is_unrunnable() -> None:
    """59 of 63. The four exceptions are a real backend limitation, not a gap here.

    A truncated active space needs a non-empty frozen core or PennyLane ignores the
    truncation and builds the full space. H2's two electrons leave no core, so H2 is
    constructible only where its FULL space fits the budget: STO-3G (4 qubits, all
    budgets) and 6-31G (8 qubits, budgets 10 and 15). cc-pVDZ's 20-qubit full space
    exceeds every budget in this phase.

    These four were originally caught at build time by the qubit-prediction check,
    after PennyLane returned 8 and 20 qubits for cells predicted at 4, 10 and 14.
    """
    cells = enumerate_sweep(TIER_A)
    unrunnable = {c.cell_id() for c in cells if not c.runnable}
    assert unrunnable == {
        "H2_6-31g_budget5_none",
        "H2_cc-pvdz_budget5_none",
        "H2_cc-pvdz_budget10_none",
        "H2_cc-pvdz_budget15_none",
    }
    assert sum(1 for c in cells if c.runnable) == 59


def test_unrunnable_h2_cells_explain_the_missing_core() -> None:
    cells = enumerate_sweep([get_molecule("H2")], bases=["cc-pvdz"], qubit_budgets=[15])
    assert not cells[0].runnable
    reason = cells[0].skip_reason or ""
    assert "no frozen core" in reason
    assert "20-qubit" in reason


def test_h2_is_runnable_where_its_full_space_fits() -> None:
    cells = enumerate_sweep([get_molecule("H2")], bases=["6-31g"], qubit_budgets=[10, 15])
    assert all(c.runnable and c.is_full_space for c in cells)
    assert {c.n_qubits for c in cells} == {8}


def test_larger_molecules_keep_a_frozen_core_so_are_unaffected() -> None:
    """The constraint must not quietly shrink the rest of the grid."""
    others = [m for m in TIER_A if m.name != "H2"]
    cells = enumerate_sweep(others)
    assert all(c.runnable for c in cells)
    for cell in cells:
        space = cell.active_space
        assert space is not None
        if not cell.is_full_space:
            assert space.n_core_orbitals(cell.molecule.n_electrons) >= 1, cell.describe()


def test_no_cell_exceeds_its_budget() -> None:
    for cell in enumerate_sweep(TIER_A):
        if cell.runnable:
            assert cell.n_qubits is not None
            assert cell.n_qubits <= cell.qubit_budget, cell.describe()


def test_realised_qubits_for_the_three_budgets() -> None:
    """The budget/realised distinction, pinned on a molecule big enough to fill them."""
    cells = enumerate_sweep([get_molecule("C6H6")], bases=["sto-3g"])
    realised = {c.qubit_budget: c.n_qubits for c in cells}
    assert realised == {5: 4, 10: 10, 15: 14}


def test_no_default_cell_is_degenerate() -> None:
    """The balanced-frontier policy must not emit single-determinant spaces."""
    degenerate = [c.describe() for c in enumerate_sweep(TIER_A) if c.is_degenerate]
    assert degenerate == []


def test_fill_policy_now_loses_cells_rather_than_producing_degenerate_ones() -> None:
    """The FILL trap is caught at validation, not merely flagged.

    A completely filled active space has no virtual orbital, so no excitation exists
    inside it and PennyLane refuses it. Validation now rejects such spaces, so the
    selector either shrinks to a valid one or reports no fit -- either way, FILL
    yields strictly fewer runnable cells than the balanced default and none of them
    is degenerate. Previously it produced runnable cells merely marked degenerate.
    """
    filled = enumerate_sweep(TIER_A, policy=ActiveSpacePolicy.FILL)
    balanced = enumerate_sweep(TIER_A)
    n_filled = sum(1 for c in filled if c.runnable)
    n_balanced = sum(1 for c in balanced if c.runnable)
    assert n_filled < n_balanced, (n_filled, n_balanced)
    assert not any(c.is_degenerate for c in filled if c.runnable)


def test_h2_cells_are_the_full_space_at_every_budget() -> None:
    cells = enumerate_sweep([get_molecule("H2")], bases=["sto-3g"])
    assert all(c.is_full_space for c in cells)
    assert {c.n_qubits for c in cells} == {4}


def test_larger_basis_grows_the_full_space_but_not_the_register() -> None:
    """The point of the basis axis: more correlation available, same qubit ceiling."""
    cells = enumerate_sweep([get_molecule("H2O")], qubit_budgets=[10])
    by_basis = {c.basis: c for c in cells}
    assert by_basis["sto-3g"].n_spin_orbitals_full == 14
    assert by_basis["cc-pvdz"].n_spin_orbitals_full == 50
    assert by_basis["sto-3g"].n_qubits == by_basis["cc-pvdz"].n_qubits == 10


def test_active_space_fraction_shrinks_with_a_bigger_basis() -> None:
    cells = enumerate_sweep([get_molecule("C6H6")], qubit_budgets=[15])
    fractions = {
        c.basis: (2 * c.active_space.active_orbitals) / c.n_spin_orbitals_full
        for c in cells
        if c.active_space
    }
    assert fractions["sto-3g"] > fractions["6-31g"] > fractions["cc-pvdz"]
    assert fractions["cc-pvdz"] < 0.07, "benzene/cc-pVDZ correlates a few percent at best"


# ------------------------------------------------------------- explicit active-space axis


def test_explicit_sizes_multiply_the_grid() -> None:
    sizes = [2, 3, 4, 5]
    cells = enumerate_sweep([get_molecule("C6H6")], bases=["sto-3g"], active_orbital_sizes=sizes)
    assert len(cells) == len(DEFAULT_QUBIT_BUDGETS) * len(sizes)


def test_explicit_size_over_budget_is_skipped_with_a_reason() -> None:
    """5 orbitals need 10 qubits, so they cannot appear under a 5-qubit budget."""
    cells = enumerate_sweep(
        [get_molecule("C6H6")], bases=["sto-3g"], qubit_budgets=[5], active_orbital_sizes=[5]
    )
    assert len(cells) == 1
    assert not cells[0].runnable
    assert "over the 5-qubit budget" in (cells[0].skip_reason or "")


def test_explicit_size_beyond_the_basis_is_skipped_with_a_reason() -> None:
    """Water/STO-3G has 7 orbitals; asking for 10 is impossible, not merely too big."""
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[30], active_orbital_sizes=[10]
    )
    assert not cells[0].runnable
    assert "basis provides 7" in (cells[0].skip_reason or "")


def test_skipped_cells_can_be_excluded() -> None:
    kwargs = {
        "molecules": [get_molecule("H2O")],
        "bases": ["sto-3g"],
        "qubit_budgets": [5],
        "active_orbital_sizes": [5],
    }
    assert len(enumerate_sweep(**kwargs, include_skipped=True)) == 1
    assert enumerate_sweep(**kwargs, include_skipped=False) == []


def test_h2_cannot_use_more_orbitals_than_sto3g_gives_it() -> None:
    cells = enumerate_sweep(
        [get_molecule("H2")], bases=["sto-3g"], qubit_budgets=[15], active_orbital_sizes=[5]
    )
    assert not cells[0].runnable


# ------------------------------------------------------------------------ mapping axis


def test_parity_reduction_lowers_the_register() -> None:
    jw = enumerate_sweep([get_molecule("C6H6")], bases=["sto-3g"], qubit_budgets=[10])
    reduced = enumerate_sweep(
        [get_molecule("C6H6")], bases=["sto-3g"], qubit_budgets=[10],
        mapping=QubitMapping.PARITY_REDUCED,
    )
    # Same budget, but the reduction lets one more orbital fit inside it.
    assert reduced[0].active_space is not None and jw[0].active_space is not None
    assert reduced[0].active_space.active_orbitals > jw[0].active_space.active_orbitals
    assert reduced[0].n_qubits is not None and reduced[0].n_qubits <= 10


# -------------------------------------------------------------------------- mechanics


def test_enumeration_is_deterministic() -> None:
    """Result filenames and any resume depend on a stable order."""
    first = [c.cell_id() for c in enumerate_sweep(TIER_A)]
    second = [c.cell_id() for c in enumerate_sweep(TIER_A)]
    assert first == second


def test_cell_ids_are_unique() -> None:
    ids = [c.cell_id() for c in enumerate_sweep(TIER_A)]
    assert len(set(ids)) == len(ids)


def test_cell_id_records_molecule_basis_budget_and_space() -> None:
    cell = enumerate_sweep([get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[10])[0]
    assert cell.cell_id().startswith("H2O_sto-3g_budget10_CAS(")


def test_basis_spelling_is_normalised_into_the_cell() -> None:
    cell = enumerate_sweep([get_molecule("H2")], bases=["cc-pVDZ"], qubit_budgets=[10])[0]
    assert cell.basis == "cc-pvdz"


def test_summarise_reports_counts_and_the_network_caveat() -> None:
    text = summarise(enumerate_sweep(TIER_A))
    assert "59/63 cells runnable" in text
    assert "CH2S" in text and "load_data" in text


def test_no_runnable_cell_is_ever_degenerate_under_either_policy() -> None:
    """Validation now makes a degenerate runnable cell unreachable by construction."""
    for policy in (ActiveSpacePolicy.BALANCED_FRONTIER, ActiveSpacePolicy.FILL):
        cells = enumerate_sweep(TIER_A, policy=policy)
        assert not any(c.is_degenerate for c in cells if c.runnable), policy


def test_unknown_basis_raises_during_enumeration() -> None:
    from mqs_molecule_generation.chem.basis import BasisSetError

    with pytest.raises(BasisSetError):
        enumerate_sweep(TIER_A, bases=["def2-svp"])


# ------------------------------------------------- untrusted basis data is a SKIP


def test_untrusted_basis_data_skips_cells_instead_of_aborting() -> None:
    """REGRESSION: Fe/cc-pVDZ raised out of enumerate_sweep and crashed --plan-only.

    An untrusted (basis, element) pair is a property of one cell, not of the request:
    Fe is sound at STO-3G and 6-31G and broken only at cc-pVDZ. So the affected cells
    are skipped with the reason recorded and the rest of the grid is still planned.
    Aborting made a correct refusal look like a crash.
    """
    from mqs_molecule_generation.chem.molecules import TIER_B

    cells = enumerate_sweep(TIER_B, bases=["sto-3g", "6-31g", "cc-pvdz"])
    assert len(cells) == 3 * 3 * 3
    untrusted = [c for c in cells if "not trustworthy" in (c.skip_reason or "")]
    assert len(untrusted) == 9
    assert all(c.basis == "cc-pvdz" for c in untrusted)
    # The trusted bases still produce cells for the molecules that are sized by policy.
    assert any(c.runnable for c in cells if c.basis in ("sto-3g", "6-31g"))


def test_trusted_bases_still_size_tier_b() -> None:
    """Sizing works for all three; Fe2S2's declared space exceeds a 15-qubit budget."""
    from mqs_molecule_generation.chem.molecules import TIER_B

    cells = enumerate_sweep(TIER_B, bases=["sto-3g"], qubit_budgets=[15])
    assert {c.n_spin_orbitals_full for c in cells} == {112, 224, 302}
    by_name = {c.molecule.name: c for c in cells}
    assert not by_name["Fe2S2"].runnable
    assert "over the 15-qubit budget" in (by_name["Fe2S2"].skip_reason or "")


def test_fe2s2_needs_twenty_two_qubits() -> None:
    """Its declared CAS(10,11) is the minimum that has a virtual orbital at S=5."""
    from mqs_molecule_generation.chem.molecules import get_molecule

    cells = enumerate_sweep(
        [get_molecule("Fe2S2")], bases=["sto-3g"], qubit_budgets=[15, 22]
    )
    by_budget = {c.qubit_budget: c for c in cells}
    assert not by_budget[15].runnable
    assert by_budget[22].runnable
    assert by_budget[22].n_qubits == 22
    assert not by_budget[22].is_degenerate


def test_unknown_basis_name_still_aborts() -> None:
    """A typo in the request is NOT a per-cell fact and must not be skipped silently."""
    from mqs_molecule_generation.chem.basis import BasisSetError

    with pytest.raises(BasisSetError, match="unknown basis set"):
        enumerate_sweep(TIER_A, bases=["def2-svp"])


def test_long_skip_reasons_are_truncated_in_the_table() -> None:
    """A 300-character reason repeated nine times makes the plan unreadable."""
    from mqs_molecule_generation.chem.molecules import TIER_B
    from mqs_molecule_generation.chem.sweep import SweepCell

    cells = enumerate_sweep(TIER_B, bases=["cc-pvdz"], qubit_budgets=[10])
    line = cells[0].describe()
    assert len(line) < SweepCell.MAX_REASON_IN_TABLE + 60
    assert line.endswith("[...]")
    # The full text is preserved for the CSV/JSON.
    assert len(cells[0].skip_reason or "") > SweepCell.MAX_REASON_IN_TABLE


def test_summary_lists_each_distinct_reason_once_in_full() -> None:
    from mqs_molecule_generation.chem.molecules import TIER_B

    text = summarise(enumerate_sweep(TIER_B, bases=["cc-pvdz"]))
    assert "1 distinct skip reason(s):" in text
    assert text.count("PennyLane reports 39 basis functions") == 1
    assert "0/9 cells runnable" in text
