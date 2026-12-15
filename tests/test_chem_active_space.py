"""Active-space validity, qubit counting, and the budget policy.

The two things most worth pinning here:
  * the parity finding -- JW qubit counts are always even, so the brief's 5/10/15
    budgets realise as 4/10/14;
  * the degeneracy trap -- "fill the budget" produces single-determinant spaces
    (CAS(10,5) for water), which the balanced-frontier policy must avoid.
"""

from __future__ import annotations

import pytest

from mqs_molecule_generation.chem.active_space import (
    ActiveSpace,
    ActiveSpaceError,
    ActiveSpacePolicy,
    QubitMapping,
    electrons_for_orbitals,
    largest_active_space_within,
    max_orbitals_within,
    n_qubits_for,
)

# Electron / orbital counts for the molecules used below (STO-3G unless stated).
H2O_E, H2O_ORB = 10, 7
BENZENE_E, BENZENE_ORB = 42, 36


# --------------------------------------------------------------------------- qubit counts


@pytest.mark.parametrize("n_orb,expected", [(1, 2), (2, 4), (5, 10), (7, 14), (36, 72)])
def test_jw_qubits_are_twice_the_orbitals(n_orb: int, expected: int) -> None:
    assert n_qubits_for(n_orb, QubitMapping.JORDAN_WIGNER) == expected


@pytest.mark.parametrize(
    "mapping",
    [QubitMapping.JORDAN_WIGNER, QubitMapping.PARITY, QubitMapping.BRAVYI_KITAEV],
)
def test_unreduced_mappings_all_cost_the_same(mapping: QubitMapping) -> None:
    assert n_qubits_for(5, mapping) == 10


def test_parity_reduction_saves_two_qubits() -> None:
    assert n_qubits_for(5, QubitMapping.PARITY_REDUCED) == 8


def test_parity_reduction_refuses_a_space_too_small_for_it() -> None:
    with pytest.raises(ActiveSpaceError, match="needs more than 2 spin orbitals"):
        n_qubits_for(1, QubitMapping.PARITY_REDUCED)


@pytest.mark.parametrize("n_orb", range(1, 20))
def test_jw_qubit_count_is_always_even(n_orb: int) -> None:
    """THE finding: no active space reaches an odd qubit count under JW.

    So the brief's 5- and 15-qubit budgets are unreachable as exact targets, which
    is why they are treated as ceilings throughout this track.
    """
    assert n_qubits_for(n_orb, QubitMapping.JORDAN_WIGNER) % 2 == 0


# --------------------------------------------------------------------- budget inversion


@pytest.mark.parametrize("budget,expected_orbitals", [(5, 2), (10, 5), (15, 7)])
def test_budget_inverts_to_orbital_ceiling(budget: int, expected_orbitals: int) -> None:
    assert max_orbitals_within(budget) == expected_orbitals


@pytest.mark.parametrize("budget,realised", [(5, 4), (10, 10), (15, 14)])
def test_the_briefs_budgets_realise_as(budget: int, realised: int) -> None:
    """5 -> 4 qubits, 10 -> 10, 15 -> 14. Stated once, here, so no table can imply 15."""
    assert n_qubits_for(max_orbitals_within(budget)) == realised


def test_budget_of_one_qubit_holds_nothing() -> None:
    assert max_orbitals_within(1) == 0


# ------------------------------------------------------------------------- validation


def test_valid_space_passes() -> None:
    ActiveSpace(6, 5).validate(H2O_E, H2O_ORB)


def test_overfilled_space_rejected() -> None:
    with pytest.raises(ActiveSpaceError, match="overfills"):
        ActiveSpace(12, 5).validate(H2O_E, H2O_ORB)


def test_more_electrons_than_the_molecule_has_rejected() -> None:
    with pytest.raises(ActiveSpaceError, match="more electrons than the molecule has"):
        ActiveSpace(12, 7).validate(H2O_E, H2O_ORB)


def test_odd_leftover_core_rejected() -> None:
    """9 of water's 10 electrons active leaves 1 outside -- no closed-shell core."""
    with pytest.raises(ActiveSpaceError, match="cannot form a doubly-occupied frozen core"):
        ActiveSpace(9, 6).validate(H2O_E, H2O_ORB)


def test_core_plus_active_must_fit_the_basis() -> None:
    """CAS(6,6) in water needs 2 core + 6 active = 8 orbitals, but STO-3G gives 7."""
    with pytest.raises(ActiveSpaceError, match="exceeds the 7 spatial orbitals"):
        ActiveSpace(6, 6).validate(H2O_E, H2O_ORB)


def test_odd_active_electrons_in_a_singlet_is_caught_by_the_parity_rule() -> None:
    """There is no separate singlet rule, and this test is why.

    With an even electron count, an odd active count ALWAYS leaves an odd core, so
    the core-parity rule fires first and a dedicated "singlet needs even active
    electrons" branch could never execute. An earlier version of the module had
    that branch; it was dead code and was removed.
    """
    with pytest.raises(ActiveSpaceError, match="cannot form a doubly-occupied frozen core"):
        ActiveSpace(5, 4).validate(12, 10, multiplicity=1)


def test_open_shell_allows_odd_active_electrons() -> None:
    """A doublet (11 electrons) legitimately carries an odd active count."""
    ActiveSpace(5, 4).validate(11, 10, multiplicity=2)


def test_mismatched_multiplicity_is_rejected() -> None:
    """A singlet with an odd electron count is a mis-declared spin state."""
    with pytest.raises(ActiveSpaceError, match="parity mismatch"):
        ActiveSpace(4, 4).validate(11, 10, multiplicity=1)


def test_doublet_with_even_electrons_is_rejected() -> None:
    with pytest.raises(ActiveSpaceError, match="parity mismatch"):
        ActiveSpace(4, 4).validate(12, 10, multiplicity=2)


def test_triplet_with_even_electrons_is_accepted() -> None:
    """Tier B/C will need this: multiplicity 3 on an even-electron system is fine."""
    ActiveSpace(4, 4).validate(12, 10, multiplicity=3)


@pytest.mark.parametrize("bad", [0, -1])
def test_nonpositive_sizes_rejected(bad: int) -> None:
    with pytest.raises(ActiveSpaceError):
        ActiveSpace(2, bad).validate(H2O_E, H2O_ORB)
    with pytest.raises(ActiveSpaceError):
        ActiveSpace(bad, 2).validate(H2O_E, H2O_ORB)


def test_core_orbital_count() -> None:
    assert ActiveSpace(6, 5).n_core_orbitals(H2O_E) == 2
    assert ActiveSpace(10, 5).n_core_orbitals(H2O_E) == 0


# -------------------------------------------------------------------------- degeneracy


def test_completely_filled_space_is_degenerate() -> None:
    """CAS(10,5): 10 electrons in 5 orbitals is one determinant -- no correlation."""
    assert ActiveSpace(10, 5).is_degenerate is True


def test_balanced_space_is_not_degenerate() -> None:
    assert ActiveSpace(6, 5).is_degenerate is False


def test_fill_policy_produces_the_degenerate_space() -> None:
    """Documents the trap the default policy exists to avoid."""
    electrons = electrons_for_orbitals(5, H2O_E, ActiveSpacePolicy.FILL)
    assert electrons == 10
    assert ActiveSpace(electrons, 5).is_degenerate is True


def test_balanced_policy_avoids_it() -> None:
    electrons = electrons_for_orbitals(5, H2O_E, ActiveSpacePolicy.BALANCED_FRONTIER)
    assert ActiveSpace(electrons, 5).is_degenerate is False
    assert electrons < 2 * 5


# ------------------------------------------------------------------- electron placement


def test_balanced_policy_keeps_core_parity() -> None:
    """Water has 10 electrons; 5 active would leave an odd core, so it must not be 5."""
    electrons = electrons_for_orbitals(5, H2O_E)
    assert (H2O_E - electrons) % 2 == 0


def test_balanced_policy_respects_the_molecules_electron_count() -> None:
    """H2 has only 2 electrons, however many orbitals the budget allows."""
    assert electrons_for_orbitals(5, 2) == 2


@pytest.mark.parametrize("n_orb", range(1, 8))
def test_balanced_policy_never_overfills(n_orb: int) -> None:
    electrons = electrons_for_orbitals(n_orb, BENZENE_E)
    assert electrons <= 2 * n_orb


# ---------------------------------------------------------------- the budget selector


@pytest.mark.parametrize(
    "budget,expected_qubits", [(5, 4), (10, 10), (15, 14)]
)
def test_selector_fills_the_budget_for_a_large_molecule(
    budget: int, expected_qubits: int
) -> None:
    space = largest_active_space_within(budget, BENZENE_E, BENZENE_ORB)
    assert space is not None
    assert space.n_qubits == expected_qubits
    assert space.n_qubits <= budget


def test_selector_never_exceeds_its_budget() -> None:
    for budget in range(2, 40):
        space = largest_active_space_within(budget, BENZENE_E, BENZENE_ORB)
        if space is not None:
            assert space.n_qubits <= budget, budget


def test_selector_output_is_always_valid() -> None:
    """Whatever it returns must survive validate() -- the selector cannot emit junk."""
    for n_elec, n_orb in [(2, 2), (10, 7), (16, 14), (24, 16), (42, 36), (42, 34)]:
        for budget in (5, 10, 15, 20):
            space = largest_active_space_within(budget, n_elec, n_orb)
            if space is not None:
                space.validate(n_elec, n_orb)


def test_selector_result_is_never_degenerate_when_avoidable() -> None:
    for n_elec, n_orb in [(10, 7), (16, 14), (42, 36)]:
        for budget in (5, 10, 15):
            space = largest_active_space_within(budget, n_elec, n_orb)
            assert space is not None
            assert not space.is_degenerate, (n_elec, n_orb, budget, space.label())


def test_water_sto3g_at_10_qubits_is_cas_6_5() -> None:
    """REGRESSION: the core-size coupling.

    Water has 10 electrons in 7 STO-3G orbitals. CAS(6,5) fits (2 core + 5 active =
    7) and uses the full 10-qubit budget. An earlier version picked the electron
    count without consulting the orbital total, chose 4 electrons, found 3 core + 5
    active = 8 > 7, and quietly fell back to CAS(4,4) -- an 8-qubit run reported
    under a 10-qubit budget.
    """
    space = largest_active_space_within(10, H2O_E, H2O_ORB)
    assert space is not None
    assert (space.active_electrons, space.active_orbitals) == (6, 5)
    assert space.n_qubits == 10
    assert space.n_core_orbitals(H2O_E) == 2


def test_more_active_electrons_can_permit_more_active_orbitals() -> None:
    """The coupling stated directly: a bigger electron count shrinks the core."""
    # 4 electrons -> 3 core orbitals -> only 4 active orbitals fit in 7.
    with pytest.raises(ActiveSpaceError):
        ActiveSpace(4, 5).validate(H2O_E, H2O_ORB)
    # 6 electrons -> 2 core orbitals -> 5 active orbitals fit.
    ActiveSpace(6, 5).validate(H2O_E, H2O_ORB)


def test_electron_chooser_respects_the_core_bound() -> None:
    chosen = electrons_for_orbitals(5, H2O_E, n_spatial_orbitals=H2O_ORB)
    assert chosen == 6
    # Without the orbital total it cannot apply the bound, and picks the balanced
    # value that does not fit -- which is why callers should always pass it.
    assert electrons_for_orbitals(5, H2O_E) == 4


def test_electron_chooser_returns_zero_when_nothing_is_valid() -> None:
    """One active orbital cannot host water's core: 4 core + 1 > ... check it declines."""
    assert electrons_for_orbitals(1, H2O_E, n_spatial_orbitals=1) == 0


def test_h2_is_its_own_full_space() -> None:
    """H2/STO-3G has 2 orbitals, so every budget gives the same full-space cell."""
    small = largest_active_space_within(5, 2, 2)
    large = largest_active_space_within(15, 2, 2)
    assert small == large
    assert small is not None
    assert small.is_full_space(2, 2)
    assert small.n_qubits == 4


def test_selector_returns_none_when_nothing_fits() -> None:
    assert largest_active_space_within(1, 10, 7) is None


def test_selector_caps_at_the_basis_not_the_budget() -> None:
    """A 20-qubit budget on water/STO-3G cannot use more than its 7 orbitals."""
    space = largest_active_space_within(20, H2O_E, H2O_ORB)
    assert space is not None
    assert space.active_orbitals <= H2O_ORB


def test_label() -> None:
    assert ActiveSpace(6, 5).label() == "CAS(6,5)"
