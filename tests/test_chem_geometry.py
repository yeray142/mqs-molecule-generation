"""Geometries: do the Cartesian coordinates actually encode the stated internal ones?

Every literature geometry is built from bond lengths and angles quoted in its own
docstring. These tests round-trip that: measure the bond lengths and angles back
out of the coordinates and check they match what was asked for. That catches the
realistic failure -- a trigonometry slip in the builder producing a plausible but
wrong structure -- which no amount of reading the constants would reveal.
"""

from __future__ import annotations

import numpy as np
import pytest

from mqs_molecule_generation.chem.geometry import (
    BOHR_IN_ANGSTROM,
    LITERATURE_GEOMETRIES,
    bond_angle_deg,
    bond_length,
    to_bohr,
)


def test_h2_bond_length() -> None:
    coords = LITERATURE_GEOMETRIES["H2"][0]()
    assert bond_length(coords, 0, 1) == pytest.approx(0.741)


def test_h2o_bond_length_and_angle() -> None:
    """Atom order is O, H, H -- the angle is at the oxygen."""
    coords = LITERATURE_GEOMETRIES["H2O"][0]()
    assert bond_length(coords, 0, 1) == pytest.approx(0.9572, abs=1e-6)
    assert bond_length(coords, 0, 2) == pytest.approx(0.9572, abs=1e-6)
    assert bond_angle_deg(coords, 1, 0, 2) == pytest.approx(104.52, abs=1e-6)


def test_nh3_bond_lengths_and_angles() -> None:
    """The C3v polar angle is derived from the HNH angle, so this checks the algebra."""
    coords = LITERATURE_GEOMETRIES["NH3"][0]()
    for h in (1, 2, 3):
        assert bond_length(coords, 0, h) == pytest.approx(1.0124, abs=1e-6)
    for a, b in [(1, 2), (2, 3), (1, 3)]:
        assert bond_angle_deg(coords, a, 0, b) == pytest.approx(106.67, abs=1e-5)


def test_nh3_is_pyramidal_not_planar() -> None:
    """A planar structure would have HNH = 120; the derivation must not collapse to it."""
    coords = LITERATURE_GEOMETRIES["NH3"][0]()
    assert bond_angle_deg(coords, 1, 0, 2) < 115.0
    assert abs(coords[1:, 2].mean()) > 0.1, "hydrogens should sit off the nitrogen plane"


def test_c2h4_geometry() -> None:
    """Order: C, C, then two H on the first C, two on the second."""
    coords = LITERATURE_GEOMETRIES["C2H4"][0]()
    assert bond_length(coords, 0, 1) == pytest.approx(1.339, abs=1e-6)
    for c, h in [(0, 2), (0, 3), (1, 4), (1, 5)]:
        assert bond_length(coords, c, h) == pytest.approx(1.086, abs=1e-6)
    assert bond_angle_deg(coords, 2, 0, 3) == pytest.approx(117.6, abs=1e-5)
    assert bond_angle_deg(coords, 4, 1, 5) == pytest.approx(117.6, abs=1e-5)


def test_c2h4_is_planar() -> None:
    coords = LITERATURE_GEOMETRIES["C2H4"][0]()
    assert np.allclose(coords[:, 2], 0.0)


def test_c2h4_hydrogens_point_away_from_the_other_carbon() -> None:
    """The sign error this caught folded all four H inward, 0.21 A apart.

    Each hydrogen must be further from the opposite carbon than its own carbon is.
    """
    coords = LITERATURE_GEOMETRIES["C2H4"][0]()
    for own, other, hydrogens in [(0, 1, (2, 3)), (1, 0, (4, 5))]:
        for h in hydrogens:
            assert bond_length(coords, h, other) > bond_length(coords, own, other), h
    # And the closest approach between hydrogens on opposite carbons stays sane.
    assert bond_length(coords, 2, 4) > 2.0


def test_benzene_ring_geometry() -> None:
    """Six C then six H. Adjacent C-C must be 1.397 and each C-H 1.084."""
    coords = LITERATURE_GEOMETRIES["C6H6"][0]()
    for i in range(6):
        j = (i + 1) % 6
        assert bond_length(coords, i, j) == pytest.approx(1.397, abs=1e-6), (i, j)
        assert bond_length(coords, i, 6 + i) == pytest.approx(1.084, abs=1e-6), i


def test_benzene_internal_angles_are_120() -> None:
    coords = LITERATURE_GEOMETRIES["C6H6"][0]()
    for i in range(6):
        prev, nxt = (i - 1) % 6, (i + 1) % 6
        assert bond_angle_deg(coords, prev, i, nxt) == pytest.approx(120.0, abs=1e-5)


def test_benzene_ch_bonds_point_radially_outward() -> None:
    """Each H should be collinear with the centre and its carbon."""
    coords = LITERATURE_GEOMETRIES["C6H6"][0]()
    for i in range(6):
        carbon, hydrogen = coords[i], coords[6 + i]
        cross = np.cross(carbon, hydrogen)
        assert np.allclose(cross, 0.0, atol=1e-9), i
        assert np.linalg.norm(hydrogen) > np.linalg.norm(carbon)


def test_benzene_is_planar() -> None:
    coords = LITERATURE_GEOMETRIES["C6H6"][0]()
    assert np.allclose(coords[:, 2], 0.0)


def test_ch2s_geometry() -> None:
    """Order: C, S, H, H. Angle at carbon."""
    coords = LITERATURE_GEOMETRIES["CH2S"][0]()
    assert bond_length(coords, 0, 1) == pytest.approx(1.611, abs=1e-6)
    assert bond_length(coords, 0, 2) == pytest.approx(1.093, abs=1e-6)
    assert bond_length(coords, 0, 3) == pytest.approx(1.093, abs=1e-6)
    assert bond_angle_deg(coords, 2, 0, 3) == pytest.approx(116.9, abs=1e-5)


def test_every_literature_geometry_has_matching_symbol_count() -> None:
    for name, (builder, symbols) in LITERATURE_GEOMETRIES.items():
        coords = builder()
        assert coords.shape == (len(symbols), 3), name


def test_no_two_atoms_coincide() -> None:
    """A duplicated coordinate makes HF diverge in a way that is hard to trace back."""
    for name, (builder, _) in LITERATURE_GEOMETRIES.items():
        coords = builder()
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                assert bond_length(coords, i, j) > 0.3, (name, i, j)


# ---------------------------------------------------------------------------- units


def test_bohr_conversion_shrinks_by_the_right_factor() -> None:
    """Getting this backwards still 'works' but shrinks every bond by 1.89."""
    angstrom = LITERATURE_GEOMETRIES["H2"][0]()
    bohr = to_bohr(angstrom)
    assert bond_length(bohr, 0, 1) == pytest.approx(0.741 / BOHR_IN_ANGSTROM)
    assert bond_length(bohr, 0, 1) > bond_length(angstrom, 0, 1)


def test_h2_bohr_bond_length_is_about_1_4() -> None:
    """The textbook H2 equilibrium separation in Bohr, as a sanity anchor."""
    bohr = to_bohr(LITERATURE_GEOMETRIES["H2"][0]())
    assert bond_length(bohr, 0, 1) == pytest.approx(1.4, abs=0.01)


def test_conversion_preserves_angles() -> None:
    angstrom = LITERATURE_GEOMETRIES["H2O"][0]()
    bohr = to_bohr(angstrom)
    assert bond_angle_deg(bohr, 1, 0, 2) == pytest.approx(
        bond_angle_deg(angstrom, 1, 0, 2)
    )


# ------------------------------------------------------------------------- rdkit path


def test_rdkit_geometry_bond_lengths_are_chemically_sane() -> None:
    """Not experimental, but an MMFF structure should still have sensible bonds."""
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry

    symbols, coords = rdkit_geometry("c1cnccn1")
    assert len(symbols) == 10
    assert sorted(symbols) == ["C"] * 4 + ["H"] * 4 + ["N"] * 2
    # Every atom should have at least one neighbour within normal bonding range.
    for i in range(len(coords)):
        nearest = min(
            bond_length(coords, i, j) for j in range(len(coords)) if j != i
        )
        assert 0.9 < nearest < 1.8, (i, symbols[i], nearest)


def test_rdkit_geometry_is_roughly_planar_for_pyrazine() -> None:
    """An aromatic ring embedding that comes out non-planar signals a bad conformer."""
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry

    _, coords = rdkit_geometry("c1cnccn1")
    centred = coords - coords.mean(axis=0)
    # Smallest singular value ~ thickness out of plane.
    thickness = np.linalg.svd(centred, compute_uv=False)[-1]
    assert thickness < 0.2, thickness


def test_rdkit_rejects_unparseable_smiles() -> None:
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry

    with pytest.raises(RuntimeError, match="could not parse"):
        rdkit_geometry("not-a-smiles((")


# --------------------------------------------------------------------- symmetrisation


def test_symmetrization_is_geometrically_a_no_op_for_pyrazine() -> None:
    """It must preserve the molecule, not reshape it.

    The MMFF94 structure is already D2h to ~1e-4 A, so imposing the symmetry should
    move nothing measurable. If this RMSD ever grows, the "clean Hamiltonian" the
    symmetrisation buys would be for a distorted molecule.
    """
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import (
        _superposition_rmsd,
        rdkit_geometry,
        symmetrize_planar_d2h,
    )

    symbols, raw = rdkit_geometry("c1cnccn1")
    fixed = symmetrize_planar_d2h(symbols, raw)
    rmsd = _superposition_rmsd(raw - raw.mean(axis=0), fixed - fixed.mean(axis=0))
    assert rmsd < 0.001, rmsd


def test_symmetrization_preserves_every_bond_length() -> None:
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry, symmetrize_planar_d2h

    symbols, raw = rdkit_geometry("c1cnccn1")
    fixed = symmetrize_planar_d2h(symbols, raw)
    pairs = [
        (i, j)
        for i in range(len(symbols))
        for j in range(i + 1, len(symbols))
        if bond_length(raw, i, j) < 1.6
    ]
    assert len(pairs) == 10, "pyrazine has 10 bonds"
    for i, j in pairs:
        assert bond_length(fixed, i, j) == pytest.approx(bond_length(raw, i, j), abs=1e-3)


def test_symmetrization_makes_the_molecule_exactly_planar() -> None:
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry, symmetrize_planar_d2h

    symbols, raw = rdkit_geometry("c1cnccn1")
    fixed = symmetrize_planar_d2h(symbols, raw)
    assert np.allclose(fixed[:, 2], 0.0)


def test_symmetrization_equalises_each_element_orbit() -> None:
    """The point of the routine: equivalent atoms become exactly equivalent."""
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry, symmetrize_planar_d2h

    symbols, raw = rdkit_geometry("c1cnccn1")
    fixed = symmetrize_planar_d2h(symbols, raw)
    for element in ("C", "N", "H"):
        rows = [i for i, s in enumerate(symbols) if s == element]
        radii = [float(np.linalg.norm(fixed[r])) for r in rows]
        assert max(radii) - min(radii) < 1e-9, (element, radii)


def test_nitrogens_sit_on_the_axis() -> None:
    pytest.importorskip("rdkit")
    from mqs_molecule_generation.chem.geometry import rdkit_geometry, symmetrize_planar_d2h

    symbols, raw = rdkit_geometry("c1cnccn1")
    fixed = symmetrize_planar_d2h(symbols, raw)
    nitrogens = [i for i, s in enumerate(symbols) if s == "N"]
    for i in nitrogens:
        assert abs(fixed[i][1]) < 1e-9, "nitrogens should lie on the x axis"


def test_symmetrization_refuses_a_molecule_it_would_distort() -> None:
    """A badly non-symmetric input must raise, not return a clean wrong structure."""
    from mqs_molecule_generation.chem.geometry import (
        SymmetrizationError,
        symmetrize_planar_d2h,
    )

    # Two N plus four C at wildly unequal radii: averaging would move atoms far.
    symbols = ["N", "N", "C", "C", "C", "C"]
    coords = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.5, 0.5, 0.0],
         [-0.5, 0.5, 0.0], [3.0, 3.0, 0.0], [-3.0, -3.0, 0.0]]
    )
    with pytest.raises(SymmetrizationError, match="RMSD"):
        symmetrize_planar_d2h(symbols, coords)


def test_symmetrization_needs_a_two_atom_axis_element() -> None:
    from mqs_molecule_generation.chem.geometry import (
        SymmetrizationError,
        symmetrize_planar_d2h,
    )

    with pytest.raises(SymmetrizationError, match="no element has exactly two atoms"):
        symmetrize_planar_d2h(["C"] * 4, np.zeros((4, 3)))


def test_symmetrization_rejects_mismatched_lengths() -> None:
    from mqs_molecule_generation.chem.geometry import (
        SymmetrizationError,
        symmetrize_planar_d2h,
    )

    with pytest.raises(SymmetrizationError, match="coordinate rows"):
        symmetrize_planar_d2h(["N", "N", "C"], np.zeros((2, 3)))


def test_superposition_rmsd_is_rotation_invariant() -> None:
    """Comparing raw coordinates would report a large change for an unchanged molecule."""
    from mqs_molecule_generation.chem.geometry import _superposition_rmsd

    a = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    theta = 0.7
    spin = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0],
         [0.0, 0.0, 1.0]]
    )
    assert _superposition_rmsd(a, a @ spin.T) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.slow
def test_symmetrization_collapses_pyrazines_noise_terms() -> None:
    """THE measured payoff, end to end.

    A 1e-4 A asymmetry inflated pyrazine's CAS(6,7)/STO-3G term count from 462 to
    2462. Symmetrising removes it entirely: 462 terms, none below the cutoff.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("pyscf")
    import pennylane as qml

    from mqs_molecule_generation.chem.geometry import (
        rdkit_geometry,
        symmetrize_planar_d2h,
        to_bohr,
    )

    symbols, raw = rdkit_geometry("c1cnccn1")
    counts = {}
    for label, geometry in (("raw", raw), ("symmetrized", symmetrize_planar_d2h(symbols, raw))):
        hamiltonian, _ = qml.qchem.molecular_hamiltonian(
            symbols, to_bohr(geometry), basis="sto-3g",
            active_electrons=6, active_orbitals=7, method="pyscf",
        )
        coefficients, _ops = hamiltonian.terms()
        magnitudes = [abs(complex(c)) for c in coefficients]
        counts[label] = (len(magnitudes), sum(1 for m in magnitudes if m <= 1e-6))

    assert counts["raw"][1] > 1000, "the raw geometry should be noise-heavy"
    assert counts["symmetrized"] == (462, 0), counts["symmetrized"]
    assert counts["raw"][0] > 5 * counts["symmetrized"][0]
