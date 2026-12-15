"""Basis-function counting: the table the whole sweep is planned on.

The per-element counts are MEASURED constants (see chem.basis), so what these
tests can check is (a) the arithmetic built on them, (b) that the molecule totals
come out at the values independently confirmed against PennyLane, and (c) that
unknown inputs raise instead of guessing. The live agreement with PennyLane is
checked by scripts/check_chem_basis.py, and by test_chem_hamiltonian's
PennyLane-marked test.
"""

from __future__ import annotations

import pytest

from mqs_molecule_generation.chem.basis import (
    BASIS_ORDER,
    BASIS_SETS,
    BASIS_UNTRUSTED,
    BasisSetError,
    n_basis_functions,
    n_spin_orbitals,
    normalise_basis,
    requires_load_data,
)

#: Expected spatial-orbital totals per Tier A molecule. Derived from the measured
#: per-element counts; H2O/cc-pVDZ = 25 and the three sulfur columns were confirmed
#: directly against PennyLane 0.45.1 when this table was written.
EXPECTED_TOTALS: dict[str, dict[str, int]] = {
    #                     sto-3g  6-31g  cc-pvdz
    "H2": {"sto-3g": 2, "6-31g": 4, "cc-pvdz": 10},
    "NH3": {"sto-3g": 8, "6-31g": 15, "cc-pvdz": 30},
    "H2O": {"sto-3g": 7, "6-31g": 13, "cc-pvdz": 25},
    "C2H4": {"sto-3g": 14, "6-31g": 26, "cc-pvdz": 50},
    "CH2S": {"sto-3g": 16, "6-31g": 26, "cc-pvdz": 44},
    "C6H6": {"sto-3g": 36, "6-31g": 66, "cc-pvdz": 120},
    "C4H4N2": {"sto-3g": 34, "6-31g": 62, "cc-pvdz": 110},
}

SYMBOLS: dict[str, list[str]] = {
    "H2": ["H", "H"],
    "NH3": ["N", "H", "H", "H"],
    "H2O": ["O", "H", "H"],
    "C2H4": ["C", "C", "H", "H", "H", "H"],
    "CH2S": ["C", "S", "H", "H"],
    "C6H6": ["C"] * 6 + ["H"] * 6,
    "C4H4N2": ["C"] * 4 + ["N"] * 2 + ["H"] * 4,
}


@pytest.mark.parametrize("molecule", sorted(EXPECTED_TOTALS))
@pytest.mark.parametrize("basis", BASIS_ORDER)
def test_molecule_totals(molecule: str, basis: str) -> None:
    assert n_basis_functions(SYMBOLS[molecule], basis) == EXPECTED_TOTALS[molecule][basis]


@pytest.mark.parametrize("molecule", sorted(EXPECTED_TOTALS))
@pytest.mark.parametrize("basis", BASIS_ORDER)
def test_spin_orbitals_are_twice_spatial(molecule: str, basis: str) -> None:
    symbols = SYMBOLS[molecule]
    assert n_spin_orbitals(symbols, basis) == 2 * n_basis_functions(symbols, basis)


def test_benzene_ccpvdz_is_240_spin_orbitals() -> None:
    """The number that makes the active-space axis mandatory rather than optional.

    240, not the 228 you get from the spherical-d convention: PennyLane's cc-pVDZ
    carbon is 15 functions, so benzene is 6*15 + 6*5 = 120 spatial orbitals. The
    spherical figure was wrong by one qubit pair per carbon.
    """
    assert n_spin_orbitals(SYMBOLS["C6H6"], "cc-pvdz") == 240


def test_ccpvdz_uses_cartesian_d_functions() -> None:
    """Carbon is 15 (3s + 2p + 1d Cartesian), NOT the textbook spherical 14.

    This is the convention that cost us two wrong predictions while writing the
    table; pinning it here means a future "correction" to 14 fails loudly.
    """
    assert BASIS_SETS["cc-pvdz"]["C"] == 15
    assert BASIS_SETS["cc-pvdz"]["H"] == 5
    assert BASIS_SETS["cc-pvdz"]["S"] == 19


def test_count_is_order_independent() -> None:
    assert n_basis_functions(["O", "H", "H"], "sto-3g") == n_basis_functions(
        ["H", "O", "H"], "sto-3g"
    )


@pytest.mark.parametrize("spelling", ["cc-pVDZ", "CC-PVDZ", " cc-pvdz ", "6-31G"])
def test_basis_spelling_is_accepted(spelling: str) -> None:
    assert normalise_basis(spelling) in BASIS_SETS


def test_unknown_basis_raises() -> None:
    with pytest.raises(BasisSetError, match="unknown basis set"):
        n_basis_functions(["H", "H"], "def2-tzvp")


def test_unknown_element_raises_rather_than_estimating() -> None:
    """An unmeasured element must stop the sweep, not get a plausible-looking count."""
    with pytest.raises(BasisSetError, match=r"no measured .* count for \['Cu'\]"):
        n_basis_functions(["Cu", "S"], "sto-3g")


def test_transition_metals_available_in_the_trusted_bases() -> None:
    """Tier B sizing: Fe/Mn/Cr at STO-3G and 6-31G match PySCF's Cartesian counts."""
    for basis, expected in [("sto-3g", 19), ("6-31g", 29)]:
        for metal in ("Fe", "Mn", "Cr"):
            assert BASIS_SETS[basis][metal] == expected


def test_untrusted_basis_data_is_refused_not_used() -> None:
    """Fe/cc-pVDZ and Mo are wrong in PennyLane; sizing a cell from them must fail.

    Measured against PySCF: Fe/cc-pVDZ is 43 spherical / 49 Cartesian but PennyLane
    reports 39 (one Cartesian f shell short), and Mo/STO-3G is 27/29 but PennyLane
    reports Fe's 19. Recording either would mis-size every cell built from it while
    looking like a result.
    """
    with pytest.raises(BasisSetError, match="not trustworthy"):
        n_basis_functions(["Fe", "S"], "cc-pvdz")
    with pytest.raises(BasisSetError, match="not trustworthy"):
        n_basis_functions(["Mo", "Fe", "S"], "sto-3g")


def test_untrusted_message_names_the_measured_discrepancy() -> None:
    with pytest.raises(BasisSetError) as excinfo:
        n_basis_functions(["Fe"], "cc-pvdz")
    message = str(excinfo.value)
    assert "39" in message and "49" in message
    assert "f shell" in message or "f functions" in message


def test_tier_b_sizing_in_the_trusted_bases() -> None:
    """The register sizes Tier B is planning against, so a change is visible."""
    fe2s2 = ["Fe"] * 2 + ["S"] * 2
    fe4s4 = ["Fe"] * 4 + ["S"] * 4
    fep = ["Fe"] + ["C"] * 20 + ["N"] * 4 + ["H"] * 12
    assert n_spin_orbitals(fe2s2, "sto-3g") == 112
    assert n_spin_orbitals(fe4s4, "sto-3g") == 224
    assert n_spin_orbitals(fep, "sto-3g") == 302
    assert n_spin_orbitals(fe2s2, "6-31g") == 168


def test_metals_need_downloaded_basis_data() -> None:
    assert requires_load_data(["Fe", "S"]) is True
    assert requires_load_data(["Cr"]) is True


def test_sulfur_flagged_as_needing_download() -> None:
    """CH2S cannot be built offline; the sweep must be able to say so up front."""
    assert requires_load_data(SYMBOLS["CH2S"]) is True
    assert requires_load_data(SYMBOLS["C6H6"]) is False


def test_tier_a_elements_are_covered_by_every_basis() -> None:
    """Tier A must be buildable at all three bases; a gap would silently drop cells.

    This no longer extends to the transition metals ON PURPOSE: cc-pVDZ omits
    Fe/Mn/Cr because PennyLane's data for them is wrong (see BASIS_UNTRUSTED), so
    the tables are deliberately asymmetric.
    """
    tier_a_elements = {"H", "C", "N", "O", "S"}
    for basis, table in BASIS_SETS.items():
        assert tier_a_elements <= set(table), basis


def test_ccpvdz_deliberately_omits_the_transition_metals() -> None:
    for metal in ("Fe", "Mn", "Cr"):
        assert metal not in BASIS_SETS["cc-pvdz"], metal
        assert ("cc-pvdz", metal) in BASIS_UNTRUSTED, metal
