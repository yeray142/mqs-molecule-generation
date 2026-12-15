"""The molecule registry: derived quantities, geometry/symbol agreement, tier boundaries."""

from __future__ import annotations

import pytest

from mqs_molecule_generation.chem.geometry import GeometryProvenance
from mqs_molecule_generation.chem.molecules import (
    ATOMIC_NUMBER,
    TIER_A,
    TIER_B_PLANNED,
    TIER_C_PLANNED,
    Tier,
    get_molecule,
    molecules_in_tier,
)

#: Electron counts, from atomic numbers. Independent of the registry's own derivation
#: so an error in ATOMIC_NUMBER cannot agree with itself.
EXPECTED_ELECTRONS = {
    "H2": 2, "NH3": 10, "H2O": 10, "C2H4": 16, "CH2S": 24, "C6H6": 42, "C4H4N2": 42,
}

EXPECTED_ATOMS = {
    "H2": 2, "NH3": 4, "H2O": 3, "C2H4": 6, "CH2S": 4, "C6H6": 12, "C4H4N2": 10,
}


def test_tier_a_membership() -> None:
    assert {m.name for m in TIER_A} == set(EXPECTED_ELECTRONS)


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_ELECTRONS.items()))
def test_electron_counts(name: str, expected: int) -> None:
    assert get_molecule(name).n_electrons == expected


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_ATOMS.items()))
def test_atom_counts(name: str, expected: int) -> None:
    assert get_molecule(name).n_atoms == expected


def test_all_tier_a_is_closed_shell_neutral() -> None:
    """Tier A's whole design assumes this; Tiers B/C are where it stops holding."""
    for m in TIER_A:
        assert m.charge == 0, m.name
        assert m.multiplicity == 1, m.name
        assert m.n_electrons % 2 == 0, m.name


def test_charge_shifts_the_electron_count() -> None:
    from dataclasses import replace

    cation = replace(get_molecule("H2O"), charge=1)
    assert cation.n_electrons == 9


def test_every_molecule_has_a_top20_rank() -> None:
    for m in TIER_A:
        assert m.top20_rank is not None and 1 <= m.top20_rank <= 20, m.name


def test_ranks_are_unique_and_ordered_as_registered() -> None:
    ranks = [m.top20_rank for m in TIER_A]
    assert len(set(ranks)) == len(ranks)
    assert ranks == sorted(ranks), "registry order should follow the source list's order"


def test_dataset_availability_matches_the_source_post() -> None:
    """Verified against the Top-20 post: only ranks 1-8 have PennyLane Datasets entries.

    This is the fact that decides whether a molecule's Hamiltonian can be loaded or
    must be built, so it is pinned rather than left as a comment.
    """
    for m in TIER_A:
        assert m.top20_rank is not None
        expected = m.top20_rank <= 8
        assert m.in_pennylane_datasets is expected, (
            f"{m.name} (rank {m.top20_rank}): datasets exist only for ranks 1-8"
        )


def test_three_of_seven_tier_a_molecules_have_no_dataset() -> None:
    """CH2S, benzene and pyrazine must be built from geometry."""
    without = sorted(m.name for m in TIER_A if not m.in_pennylane_datasets)
    assert without == ["C4H4N2", "C6H6", "CH2S"]


def test_only_ch2s_needs_downloaded_basis_data() -> None:
    needs = sorted(m.name for m in TIER_A if m.requires_load_data)
    assert needs == ["CH2S"]


def test_unknown_molecule_raises() -> None:
    with pytest.raises(KeyError, match="unknown molecule"):
        get_molecule("FeMoco")


def test_atomic_numbers_cover_every_registered_symbol() -> None:
    for m in TIER_A:
        for symbol in m.symbols:
            assert symbol in ATOMIC_NUMBER, symbol


# ------------------------------------------------------------------------ geometry link


@pytest.mark.parametrize("molecule", [m for m in TIER_A if m.geometry_provenance is GeometryProvenance.LITERATURE])
def test_literature_geometry_symbols_match_the_registry(molecule) -> None:
    """PennyLane pairs symbols[i] with geometry[i]; a mismatch builds another molecule."""
    symbols, coords = molecule.geometry(unit="bohr")
    assert symbols == molecule.symbols
    assert coords.shape == (molecule.n_atoms, 3)


def test_rdkit_geometry_molecule_has_the_right_atoms() -> None:
    pytest.importorskip("rdkit")
    pyrazine = get_molecule("C4H4N2")
    symbols, coords = pyrazine.geometry(unit="angstrom")
    assert sorted(symbols) == sorted(pyrazine.symbols)
    assert coords.shape == (pyrazine.n_atoms, 3)


def test_rdkit_geometry_is_reproducible() -> None:
    """Fixed embedding seed: two calls must give identical coordinates."""
    pytest.importorskip("rdkit")
    import numpy as np

    _, first = get_molecule("C4H4N2").geometry(unit="angstrom")
    _, second = get_molecule("C4H4N2").geometry(unit="angstrom")
    np.testing.assert_allclose(first, second)


def test_bad_unit_rejected() -> None:
    with pytest.raises(ValueError, match="unit must be"):
        get_molecule("H2").geometry(unit="nanometre")


# ---------------------------------------------------------------------- tier boundaries


def test_tier_a_is_implemented() -> None:
    assert molecules_in_tier(Tier.A_SMALL_ORGANICS) == TIER_A
    assert molecules_in_tier("a_small_organics") == TIER_A


def test_tier_b_is_now_specified() -> None:
    """Tier B has specs (see test_chem_tier_b.py); it is gated on inputs, not missing."""
    assert len(molecules_in_tier(Tier.B_METAL_CENTRES)) == 3


def test_tier_c_is_specified_for_what_it_can_build() -> None:
    """Two of the four planned members build; the other two are recorded, not dropped."""
    from mqs_molecule_generation.chem.molecules import TIER_C_UNREACHABLE

    assert len(molecules_in_tier(Tier.C_STRONGLY_CORRELATED)) == 2
    assert set(TIER_C_UNREACHABLE) == {"oxo-Mn(salen)", "FeMoco"}


def test_an_empty_tier_would_still_refuse() -> None:
    """Returning () would let a sweep 'succeed' over nothing and report no problem.

    No tier is empty now, so the guard is exercised against an emptied TIERS entry
    rather than deleted along with the last empty tier.
    """
    from mqs_molecule_generation.chem import molecules as registry

    original = registry.TIERS[Tier.C_STRONGLY_CORRELATED]
    registry.TIERS[Tier.C_STRONGLY_CORRELATED] = ((), False, original[2])
    try:
        with pytest.raises(NotImplementedError) as excinfo:
            molecules_in_tier(Tier.C_STRONGLY_CORRELATED)
        message = str(excinfo.value)
        assert "multiplicity" in message
        assert "FeMoco" in message
    finally:
        registry.TIERS[Tier.C_STRONGLY_CORRELATED] = original


def test_planned_tiers_cover_the_briefs_molecules() -> None:
    planned = " ".join(TIER_B_PLANNED + TIER_C_PLANNED)
    for expected in ["2Fe-2S", "porphyrin", "MnC", "Cr2", "salen", "FeMoco"]:
        assert expected in planned, expected
