"""Tier B: metal centres. Specified and sized, but gated on chemistry inputs.

Tier B differs from Tier A in three ways that this file pins down, because each one
is a place where the code could produce a confident wrong number instead of refusing:

  * **Open-shell.** PennyLane's ``dhf`` and ``pyscf`` backends reject multiplicity > 1
    outright, so every Tier B molecule needs ``openfermion``. Tier A's results came
    from code paths that cannot build a single Tier B molecule.
  * **Geometry cannot be derived here.** No literature internal coordinates for
    iron-sulfur clusters or metalloporphyrins live in this repo, and MMFF94 has no
    parameters for them, so geometries come from external XYZ files.
  * **The active space must be stated.** The balanced-frontier policy picks orbitals
    by energy order, which for a transition-metal centre can exclude the d manifold
    the system is about.

``missing_inputs`` is the gate, and ``test_tier_b_molecules_are_all_blocked`` is the
test that keeps it honest: if someone later gives these molecules defaults, that test
fails rather than the sweep quietly reporting results built on guesses.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mqs_molecule_generation.chem.geometry import (
    GeometryFileError,
    GeometryProvenance,
    read_xyz,
)
from mqs_molecule_generation.chem.hamiltonian import (
    OPEN_SHELL_METHODS,
    HamiltonianBuildError,
    build_hamiltonian,
)
from mqs_molecule_generation.chem.molecules import (
    TIER_B,
    TIER_C_PLANNED,
    MoleculeSpec,
    Tier,
    missing_inputs,
    molecules_in_tier,
)
from mqs_molecule_generation.chem.sweep import enumerate_sweep

O2_XYZ = """2
O2 triplet, r(OO) = 1.208 A
O 0.0 0.0 0.0
O 0.0 0.0 1.208
"""


@pytest.fixture
def o2_file(tmp_path: Path) -> Path:
    path = tmp_path / "o2.xyz"
    path.write_text(O2_XYZ)
    return path


def o2_spec(geometry_file: Path | None, **overrides) -> MoleculeSpec:
    """A fully-specified open-shell molecule, for exercising the Tier B path.

    O2 triplet is used rather than a real Tier B molecule because its geometry is a
    single well-known bond length, so the test does not depend on metal coordinates
    this repo deliberately does not hold. It is NOT a Tier B target.
    """
    spec = MoleculeSpec(
        name="O2_triplet", formula="O2 (3-Sigma-g-)", symbols=["O", "O"],
        charge=0, multiplicity=3, tier=Tier.B_METAL_CENTRES,
        geometry_provenance=GeometryProvenance.EXTERNAL_XYZ,
        geometry_file=geometry_file, required_active_space=(4, 4),
        chemistry_confirmed=True,
    )
    return replace(spec, **overrides) if overrides else spec


# ----------------------------------------------------------------------- the registry


def test_tier_b_membership() -> None:
    assert {m.name for m in TIER_B} == {"Fe2S2", "Fe4S4", "FeP"}
    assert molecules_in_tier(Tier.B_METAL_CENTRES) == TIER_B


def test_tier_b_covers_the_briefs_species() -> None:
    """Iron-sulfur clusters and an iron-porphyrin, per the brief."""
    formulas = " ".join(m.formula for m in TIER_B)
    assert "2Fe-2S" in formulas
    assert "4Fe-4S" in formulas
    assert "porphyrin" in formulas


@pytest.mark.parametrize("molecule", TIER_B, ids=lambda m: m.name)
def test_every_tier_b_molecule_is_fully_specified(molecule: MoleculeSpec) -> None:
    """Tier B is complete: geometry, spin state and active space are all supplied.

    The gate itself is unchanged and still has teeth -- see
    ``test_the_gate_still_refuses_an_underspecified_molecule``, which builds a spec
    missing each input in turn and checks it is refused.
    """
    assert missing_inputs(molecule) == []
    assert molecule.chemistry_confirmed is True
    assert molecule.required_active_space is not None
    assert "PLACEHOLDER" not in molecule.notes


@pytest.mark.parametrize("molecule", TIER_B, ids=lambda m: m.name)
def test_tier_b_geometries_are_declared_models_not_measurements(
    molecule: MoleculeSpec,
) -> None:
    """None of these is a crystal structure, and the provenance has to say so.

    An idealised model is a defensible input for resource counting -- Tier A showed
    term counts follow exact symmetry far more than geometric accuracy -- but only
    while it is labelled as one. A structure that silently claimed to be measured
    would make every energy from it look comparable with the literature.
    """
    assert molecule.geometry_provenance is GeometryProvenance.IDEALIZED_MODEL
    symbols, _ = molecule.geometry(unit="angstrom")
    assert symbols == molecule.symbols


def test_the_gate_still_refuses_an_underspecified_molecule() -> None:
    """THE guard, now that no registry entry trips it.

    Tier B molecules used to be the live examples of a blocked molecule. They are
    specified now, so the gate is exercised against a spec built to be incomplete --
    otherwise "every molecule passes" could mean the gate had been removed.
    """
    incomplete = MoleculeSpec(
        name="NotSpecified", formula="FeS (invented)", symbols=["Fe", "S"],
        charge=0, multiplicity=3, tier=Tier.B_METAL_CENTRES,
        geometry_provenance=GeometryProvenance.EXTERNAL_XYZ,
        geometry_file=None, required_active_space=None, chemistry_confirmed=False,
    )
    gaps = missing_inputs(incomplete)
    assert len(gaps) == 3, gaps
    joined = " ".join(gaps)
    assert "geometry" in joined
    assert "multiplicity" in joined
    assert "active space" in joined


def test_fe4s4_is_fully_specified() -> None:
    """The cubane: 2+ core, high-spin S=9, CAS(22,21) at 42 qubits."""
    from mqs_molecule_generation.chem.molecules import get_molecule

    fe4s4 = get_molecule("Fe4S4")
    assert fe4s4.charge == 2, "bare oxidised core is 2+, not the ligated 2-"
    assert fe4s4.multiplicity == 19, "S=9: 2 Fe(III) d5 + 2 Fe(II) d6, aligned"
    assert fe4s4.required_active_space == (22, 21)
    assert fe4s4.n_electrons == 166


def test_fe4s4_geometry_is_an_exact_cube() -> None:
    """Td by construction from r(Fe-Fe)=2.73 and r(Fe-S)=2.29 A."""
    import numpy as np

    from mqs_molecule_generation.chem.geometry import bond_length
    from mqs_molecule_generation.chem.molecules import get_molecule

    symbols, coords = get_molecule("Fe4S4").geometry(unit="angstrom")
    assert symbols == ["Fe"] * 4 + ["S"] * 4
    irons, sulfurs = range(4), range(4, 8)
    for i in irons:
        for j in irons:
            if i < j:
                assert bond_length(coords, i, j) == pytest.approx(2.73)
    # Each iron has exactly three short contacts to sulfur, at r(Fe-S).
    for i in irons:
        contacts = sorted(bond_length(coords, i, j) for j in sulfurs)
        assert contacts[:3] == pytest.approx([2.29] * 3)
        assert contacts[3] > 3.0, "the fourth sulfur is across the cube, not bonded"
    assert np.allclose(coords.mean(axis=0), 0.0, atol=1e-12), "cube must be centred"


def test_fe4s4_3d_manifold_alone_is_refused() -> None:
    """CAS(22,20) over the 3d manifold has no virtual orbital at S=9, as for Fe2S2."""
    from mqs_molecule_generation.chem.active_space import ActiveSpace, ActiveSpaceError

    with pytest.raises(ActiveSpaceError, match="no virtual orbitals"):
        ActiveSpace(22, 20).validate(166, 112, multiplicity=19)
    ActiveSpace(22, 21).validate(166, 112, multiplicity=19)


def test_fep_geometry_satisfies_its_stated_internals() -> None:
    """The porphine ring is solved from PORPHINE_INTERNALS, not hand-typed."""
    import numpy as np

    from mqs_molecule_generation.chem.geometry import PORPHINE_INTERNALS, bond_length
    from mqs_molecule_generation.chem.molecules import get_molecule

    symbols, coords = get_molecule("FeP").geometry(unit="angstrom")
    assert symbols == ["Fe"] + ["C"] * 20 + ["N"] * 4 + ["H"] * 12
    assert np.allclose(coords[:, 2], 0.0), "porphine must be planar"
    nitrogens = [i for i, s in enumerate(symbols) if s == "N"]
    for n_index in nitrogens:
        assert bond_length(coords, 0, n_index) == pytest.approx(
            PORPHINE_INTERNALS["r_fe_n"]
        )
    # Every hydrogen sits at r(C-H) from exactly one carbon.
    carbons = [i for i, s in enumerate(symbols) if s == "C"]
    for h_index in (i for i, s in enumerate(symbols) if s == "H"):
        close = [c for c in carbons
                 if bond_length(coords, h_index, c) == pytest.approx(
                     PORPHINE_INTERNALS["r_ch"], abs=1e-9)]
        assert len(close) == 1, f"H {h_index} has {len(close)} C-H partners"


def test_fep_active_space_fits_a_ten_qubit_register() -> None:
    """The Fe 3d manifold at the triplet does have virtuals, unlike the Fe-S cores."""
    from mqs_molecule_generation.chem.active_space import ActiveSpace
    from mqs_molecule_generation.chem.molecules import get_molecule

    fep = get_molecule("FeP")
    assert fep.required_active_space == (6, 5)
    ActiveSpace(6, 5).validate(fep.n_electrons, 151, multiplicity=3)


def test_fe2s2_is_fully_specified() -> None:
    """Fe2S2 is resolved: idealised geometry, high-spin reference, explicit space."""
    from mqs_molecule_generation.chem.molecules import get_molecule

    fe2s2 = get_molecule("Fe2S2")
    assert missing_inputs(fe2s2) == []
    assert fe2s2.charge == 2, "bare oxidised core is formally 2+, not the ligated 2-"
    assert fe2s2.multiplicity == 11, "high-spin S=5: two Fe(III) d5 centres aligned"
    assert fe2s2.required_active_space == (10, 11)
    assert fe2s2.geometry_provenance is GeometryProvenance.IDEALIZED_MODEL


def test_fe2s2_geometry_matches_its_stated_parameters() -> None:
    """Built from r(Fe-Fe)=2.70 and r(Fe-S)=2.20 A, with D2h exact by construction."""
    from mqs_molecule_generation.chem.geometry import bond_angle_deg, bond_length
    from mqs_molecule_generation.chem.molecules import get_molecule

    symbols, coords = get_molecule("Fe2S2").geometry(unit="angstrom")
    assert symbols == ["Fe", "Fe", "S", "S"]
    assert bond_length(coords, 0, 1) == pytest.approx(2.70)
    for fe in (0, 1):
        for s in (2, 3):
            assert bond_length(coords, fe, s) == pytest.approx(2.20)
    assert bond_length(coords, 2, 3) == pytest.approx(3.474, abs=1e-3)
    # Planar rhombus: the Fe-S-Fe and S-Fe-S angles must sum to 360 over the ring.
    assert bond_angle_deg(coords, 0, 2, 1) + bond_angle_deg(coords, 2, 0, 3) == (
        pytest.approx(180.0, abs=1e-6)
    )
    import numpy as np

    assert np.allclose(coords[:, 2], 0.0), "core must be planar"


def test_fe2s2_3d_manifold_alone_is_refused() -> None:
    """CAS(10,10) over the 3d manifold has no virtual orbital at S=5.

    This is the measured floor: PennyLane refuses it with "there are no virtual
    orbitals in the active space", and the validator now says so first.
    """
    from mqs_molecule_generation.chem.active_space import ActiveSpace, ActiveSpaceError

    with pytest.raises(ActiveSpaceError, match="no virtual orbitals"):
        ActiveSpace(10, 10).validate(82, 56, multiplicity=11)
    # One more orbital is enough, and that is what the registry declares.
    ActiveSpace(10, 11).validate(82, 56, multiplicity=11)


def test_tier_a_molecules_are_not_blocked() -> None:
    """The gate must not catch Tier A, which is fully specified."""
    from mqs_molecule_generation.chem.molecules import TIER_A

    for molecule in TIER_A:
        assert missing_inputs(molecule) == [], molecule.name


def test_supplying_the_inputs_clears_the_gate(o2_file: Path) -> None:
    assert missing_inputs(o2_spec(o2_file)) == []


def test_each_input_clears_only_its_own_gap(o2_file: Path) -> None:
    assert "geometry (--geometry-file <file.xyz>)" in missing_inputs(o2_spec(None))
    assert any(
        "multiplicity" in gap
        for gap in missing_inputs(o2_spec(o2_file, chemistry_confirmed=False))
    )
    assert any(
        "active space" in gap
        for gap in missing_inputs(o2_spec(o2_file, required_active_space=None))
    )


def test_tier_c_is_specified_for_the_two_tractable_members() -> None:
    from mqs_molecule_generation.chem.molecules import TIER_C

    assert {m.name for m in TIER_C} == {"Cr2", "MnC"}
    assert molecules_in_tier(Tier.C_STRONGLY_CORRELATED) == TIER_C
    for molecule in TIER_C:
        assert missing_inputs(molecule) == []
        assert molecule.required_active_space is not None


def test_tier_c_records_what_it_cannot_reach_and_why() -> None:
    """The two planned members that are not built must stay visible, with reasons.

    Dropping them would turn "Tier C is complete" into a claim about four molecules
    when it is a claim about two.
    """
    from mqs_molecule_generation.chem.molecules import TIER_C_UNREACHABLE

    assert set(TIER_C_UNREACHABLE) == {"oxo-Mn(salen)", "FeMoco"}
    assert "Mo data is wrong" in TIER_C_UNREACHABLE["FeMoco"]
    assert "geometry" in TIER_C_UNREACHABLE["oxo-Mn(salen)"]
    # The planned membership still lists all four, built or not.
    assert "FeMoco (stretch)" in TIER_C_PLANNED
    assert "oxo-Mn(salen)" in TIER_C_PLANNED


def test_tier_c_members_are_strongly_correlated_and_say_so() -> None:
    """Their energies are not results, and the registry has to be explicit about it."""
    from mqs_molecule_generation.chem.molecules import TIER_C

    for molecule in TIER_C:
        assert "NOT a result" in molecule.notes or "not comparable" in molecule.notes


# --------------------------------------------------------------------- register sizes


@pytest.mark.parametrize(
    "name,sto3g,b631g",
    [("Fe2S2", 112, 168), ("Fe4S4", 224, 336), ("FeP", 302, 538)],
)
def test_tier_b_full_space_sizes(name: str, sto3g: int, b631g: int) -> None:
    """Sizing works without any of the blocked inputs -- planning precedes chemistry."""
    molecule = next(m for m in TIER_B if m.name == name)
    assert molecule.n_spin_orbitals("sto-3g") == sto3g
    assert molecule.n_spin_orbitals("6-31g") == b631g


def test_tier_b_cannot_be_sized_at_ccpvdz() -> None:
    """PennyLane's cc-pVDZ Fe data is wrong, so sizing from it must fail, not proceed."""
    from mqs_molecule_generation.chem.basis import BasisSetError

    for molecule in TIER_B:
        with pytest.raises(BasisSetError, match="not trustworthy"):
            molecule.n_spin_orbitals("cc-pvdz")


def test_tier_b_electron_counts_are_derived() -> None:
    fe2s2 = next(m for m in TIER_B if m.name == "Fe2S2")
    # 2 Fe (26) + 2 S (16) = 84, minus charge +2 -> 82 electrons.
    assert fe2s2.n_electrons == 82


# ------------------------------------------------------------------- geometry loading


def test_read_xyz_round_trips(o2_file: Path) -> None:
    symbols, coords = read_xyz(o2_file)
    assert symbols == ["O", "O"]
    assert coords.shape == (2, 3)
    assert coords[1][2] == pytest.approx(1.208)


def test_geometry_is_loaded_through_the_spec(o2_file: Path) -> None:
    symbols, coords = o2_spec(o2_file).geometry(unit="bohr")
    assert symbols == ["O", "O"]
    # 1.208 A in Bohr.
    assert float(abs(coords[1][2])) == pytest.approx(2.283, abs=0.01)


def test_missing_geometry_file_explains_why_none_is_shipped() -> None:
    """No registry entry needs an external file now, so the message is pinned here.

    It still matters: an added molecule with EXTERNAL_XYZ provenance and no file must
    say what to supply rather than failing somewhere inside PySCF.
    """
    molecule = MoleculeSpec(
        name="NeedsAFile", formula="FeS (invented)", symbols=["Fe", "S"],
        charge=0, multiplicity=3, tier=Tier.B_METAL_CENTRES,
        geometry_provenance=GeometryProvenance.EXTERNAL_XYZ, geometry_file=None,
    )
    with pytest.raises(ValueError, match="needs an external geometry"):
        molecule.geometry()


def test_geometry_atoms_must_match_the_registry(tmp_path: Path) -> None:
    """A geometry file for the wrong molecule must not be silently accepted."""
    wrong = tmp_path / "wrong.xyz"
    wrong.write_text("2\nnot O2\nH 0 0 0\nH 0 0 0.74\n")
    with pytest.raises(AssertionError, match="contains atoms"):
        o2_spec(wrong).geometry()


def test_nonexistent_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(GeometryFileError, match="no such geometry file"):
        read_xyz(tmp_path / "absent.xyz")


def test_atom_count_mismatch_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("5\nclaims five, gives two\nO 0 0 0\nO 0 0 1.2\n")
    with pytest.raises(GeometryFileError, match="declares 5 atoms but 2"):
        read_xyz(path)


def test_unparseable_coordinates_rejected_with_the_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("2\ncomment\nO 0 0 0\nO 0 0 oops\n")
    with pytest.raises(GeometryFileError, match=r":4: could not parse"):
        read_xyz(path)


def test_truncated_line_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("2\ncomment\nO 0 0 0\nO 0 0\n")
    with pytest.raises(GeometryFileError, match=r":4: expected"):
        read_xyz(path)


def test_bad_header_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("not-a-number\ncomment\nO 0 0 0\n")
    with pytest.raises(GeometryFileError, match="must be the atom count"):
        read_xyz(path)


def test_coincident_atoms_rejected(tmp_path: Path) -> None:
    """Overlapping atoms make HF diverge in a way that is hard to trace back."""
    path = tmp_path / "bad.xyz"
    path.write_text("2\noverlapping\nO 0 0 0\nO 0 0 0.05\n")
    with pytest.raises(GeometryFileError, match="not a physical structure"):
        read_xyz(path)


def test_too_short_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("1\n")
    with pytest.raises(GeometryFileError, match="needs an atom count"):
        read_xyz(path)


# ------------------------------------------------------- declared active space in sweep


def test_declared_active_space_is_used_verbatim(o2_file: Path) -> None:
    cells = enumerate_sweep([o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[10])
    assert len(cells) == 1
    space = cells[0].active_space
    assert space is not None
    assert (space.active_electrons, space.active_orbitals) == (4, 4)
    assert space.n_qubits == 8


def test_declared_active_space_is_not_shrunk_to_fit(o2_file: Path) -> None:
    """A deliberate choice that does not fit is reported, not quietly adjusted.

    This is the opposite of Tier A's policy, where the space is sized to the budget.
    """
    cells = enumerate_sweep([o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[5])
    assert not cells[0].runnable
    reason = cells[0].skip_reason or ""
    assert "over the 5-qubit budget" in reason
    assert "chosen deliberately" in reason


def test_invalid_declared_active_space_is_reported(o2_file: Path) -> None:
    spec = o2_spec(o2_file, required_active_space=(40, 4))
    cells = enumerate_sweep([spec], bases=["sto-3g"], qubit_budgets=[15])
    assert not cells[0].runnable
    assert "declared active space is invalid" in (cells[0].skip_reason or "")


def test_declared_space_ignores_the_policy(o2_file: Path) -> None:
    """Passing explicit sizes must not override a molecule's own declared space."""
    cells = enumerate_sweep(
        [o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[15],
        active_orbital_sizes=[2, 3],
    )
    assert len(cells) == 1
    space = cells[0].active_space
    assert space is not None
    assert space.active_orbitals == 4


# ------------------------------------------------------------------ open-shell backends


def test_open_shell_backends() -> None:
    """Two backends handle open-shell; pyscf_symmetry is the gauge-fixed one."""
    assert frozenset({"openfermion", "pyscf_symmetry"}) == OPEN_SHELL_METHODS


@pytest.mark.parametrize("method", ["dhf", "pyscf"])
def test_closed_shell_backends_refuse_open_shell_with_a_route_forward(
    o2_file: Path, method: str
) -> None:
    """Measured PennyLane behaviour, surfaced as our own actionable error."""
    cells = enumerate_sweep([o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[10])
    with pytest.raises(HamiltonianBuildError) as excinfo:
        build_hamiltonian(cells[0], method=method)
    message = str(excinfo.value)
    assert "multiplicity 3" in message
    assert "does not support open-shell" in message
    assert "--method openfermion" in message


def test_closed_shell_molecule_still_works_on_pyscf() -> None:
    """The open-shell guard must not block Tier A."""
    from mqs_molecule_generation.chem.molecules import get_molecule

    cells = enumerate_sweep([get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[10])
    from tests.test_chem_hamiltonian import fake_builder

    result = build_hamiltonian(cells[0], builder=fake_builder(), method="pyscf")
    assert result.n_qubits == 10


def test_missing_openfermion_gets_an_actionable_hint(o2_file: Path) -> None:
    def no_openfermion(*args, **kwargs):
        raise ImportError("No module named 'openfermionpyscf'")

    cells = enumerate_sweep([o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[10])
    with pytest.raises(HamiltonianBuildError, match="openfermion openfermionpyscf"):
        build_hamiltonian(cells[0], builder=no_openfermion, method="openfermion")


@pytest.mark.slow
def test_real_open_shell_build_end_to_end(o2_file: Path) -> None:
    """The whole Tier B path on a real open-shell molecule.

    External XYZ geometry + multiplicity 3 + explicit active space + openfermion.
    O2 triplet at CAS(4,4) gives 8 qubits and 81 terms, against 61 for the
    closed-shell singlet at the same active space -- the open-shell case is denser
    because fewer integrals are forced to zero.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("openfermionpyscf")
    cells = enumerate_sweep([o2_spec(o2_file)], bases=["sto-3g"], qubit_budgets=[10])
    result = build_hamiltonian(cells[0], method="openfermion")
    assert result.n_qubits == 8
    assert result.n_terms == 81
    assert result.method == "openfermion"
    assert result.coefficient_one_norm_core_free is not None
    assert result.coefficient_one_norm_core_free > 0


# ------------------------------------------------------- the open-shell validation case


def test_validation_case_is_open_shell_and_self_contained() -> None:
    """It must need no external file, or it cannot serve as a pre-flight check."""
    from mqs_molecule_generation.chem.molecules import OPEN_SHELL_VALIDATION

    assert OPEN_SHELL_VALIDATION.multiplicity == 3
    assert OPEN_SHELL_VALIDATION.geometry_provenance is GeometryProvenance.LITERATURE
    assert missing_inputs(OPEN_SHELL_VALIDATION) == []
    assert OPEN_SHELL_VALIDATION.required_active_space == (4, 4)


def test_validation_case_is_not_a_benchmark_target() -> None:
    """It must not leak into any tier's membership."""
    from mqs_molecule_generation.chem.molecules import (
        OPEN_SHELL_VALIDATION,
        TIER_A,
        TIER_B,
    )

    names = {m.name for m in TIER_A + TIER_B}
    assert OPEN_SHELL_VALIDATION.name not in names
    assert "not a benchmark target" in OPEN_SHELL_VALIDATION.notes


def test_validation_case_geometry_is_the_known_bond_length() -> None:
    from mqs_molecule_generation.chem.geometry import bond_length
    from mqs_molecule_generation.chem.molecules import OPEN_SHELL_VALIDATION

    _, coords = OPEN_SHELL_VALIDATION.geometry(unit="angstrom")
    assert bond_length(coords, 0, 1) == pytest.approx(1.208)


def test_validation_case_sizes_to_eight_qubits() -> None:
    from mqs_molecule_generation.chem.molecules import OPEN_SHELL_VALIDATION

    cell = enumerate_sweep(
        [OPEN_SHELL_VALIDATION], bases=["sto-3g"], qubit_budgets=[10]
    )[0]
    assert cell.runnable
    assert cell.n_qubits == 8


@pytest.mark.slow
def test_validation_case_reproduces_its_reference_result() -> None:
    """8 qubits / 81 terms is what --validate-open-shell asserts; pin it here too."""
    pytest.importorskip("pennylane")
    pytest.importorskip("openfermionpyscf")
    from mqs_molecule_generation.chem.molecules import OPEN_SHELL_VALIDATION

    cell = enumerate_sweep(
        [OPEN_SHELL_VALIDATION], bases=["sto-3g"], qubit_budgets=[10]
    )[0]
    result = build_hamiltonian(cell, method="openfermion")
    assert (result.n_qubits, result.n_terms) == (8, 81)


@pytest.mark.slow
def test_fe2s2_high_spin_reference_converges_and_the_singlet_does_not() -> None:
    """THE reference-state decision, settled by measurement rather than by argument.

    ROHF converges cleanly for the high-spin S=5 determinant but FAILS to converge for
    the closed-shell singlet, which also lands ~1.5 Ha higher. So the physically
    motivated single determinant is usable and the naive one is not even solvable --
    which is why the registry ships multiplicity 11.
    """
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    from mqs_molecule_generation.chem.molecules import get_molecule

    symbols, coords = get_molecule("Fe2S2").geometry(unit="angstrom")
    atoms = [(s, tuple(c)) for s, c in zip(symbols, coords, strict=True)]
    results = {}
    for label, spin in (("high_spin", 10), ("singlet", 0)):
        mol = gto.M(atom=atoms, basis="sto-3g", charge=2, spin=spin, cart=True, verbose=0)
        mf = scf.ROHF(mol)
        mf.max_cycle, mf.conv_tol = 200, 1e-7
        results[label] = (mf.kernel(), mf.converged)

    # Only the robust facts are asserted. The high-spin determinant must converge and
    # must lie below the singlet by a wide margin (~1.5 Ha when first measured).
    #
    # NOT asserted: that the singlet fails to converge. It did when this was measured,
    # and that is what motivated the choice, but SCF convergence depends on the initial
    # guess and on prior state in the process -- an earlier version of this test
    # asserted it and passed alone while failing in the full file. Pinning a flaky
    # numerical outcome would make the suite unreliable, not the finding stronger.
    assert results["high_spin"][1] is True, "high-spin reference must converge"
    assert results["high_spin"][0] < results["singlet"][0] - 0.5, (
        f"high-spin should sit well below the singlet: {results}"
    )


@pytest.mark.slow
def test_fe2s2_builds_at_twenty_two_qubits() -> None:
    """End-to-end Tier B: idealised geometry + S=5 + CAS(10,11) + openfermion.

    Fe2S2 at 22 qubits is far denser than anything in Tier A: ~8500 significant terms
    against benzene's 802 at 14 qubits.
    """
    pytest.importorskip("pennylane")
    pytest.importorskip("openfermionpyscf")
    from mqs_molecule_generation.chem.molecules import get_molecule

    cell = enumerate_sweep(
        [get_molecule("Fe2S2")], bases=["sto-3g"], qubit_budgets=[22]
    )[0]
    assert cell.runnable
    result = build_hamiltonian(cell, method="openfermion")
    assert result.n_qubits == 22
    assert result.n_terms_significant is not None
    assert result.n_terms_significant > 5000, result.n_terms_significant


# ------------------------------------------------- orbital-gauge / thread sensitivity


def test_thread_warning_fires_only_for_open_shell(monkeypatch) -> None:
    from mqs_molecule_generation.chem.hamiltonian import thread_warning

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    assert thread_warning(1) is None, "closed-shell builds are reproducible"
    assert thread_warning(11) is not None


def test_thread_warning_silenced_when_threads_are_pinned(monkeypatch) -> None:
    from mqs_molecule_generation.chem.hamiltonian import thread_warning

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert thread_warning(11) is None


def test_thread_warning_names_the_remedy_and_the_caveat(monkeypatch) -> None:
    """It must say both "pin the threads" AND "that is not canonical"."""
    from mqs_molecule_generation.chem.hamiltonian import thread_warning

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    message = thread_warning(11)
    assert message is not None
    assert "OMP_NUM_THREADS=1" in message
    assert "gauge" in message


# ------------------------------------------- the symmetry-adapted (gauge-fixed) backend


def test_pyscf_symmetry_is_an_open_shell_backend() -> None:
    from mqs_molecule_generation.chem.hamiltonian import BUILD_METHODS, OPEN_SHELL_METHODS

    assert "pyscf_symmetry" in BUILD_METHODS
    assert "pyscf_symmetry" in OPEN_SHELL_METHODS


def test_pyscf_symmetry_rejects_non_jordan_wigner() -> None:
    """It implements one mapping; silently ignoring the request would be worse."""
    from mqs_molecule_generation.chem.hamiltonian import _pyscf_symmetry_builder

    with pytest.raises(ValueError, match="Jordan-Wigner only"):
        _pyscf_symmetry_builder(
            ["H", "H"], [[0, 0, 0], [0, 0, 1.4]], "sto-3g", 0, 1, 2, 2, "parity", False
        )


@pytest.mark.slow
def test_pyscf_symmetry_reproduces_a_known_closed_shell_answer() -> None:
    """THE correctness gate for the integral convention.

    H2O CAS(6,5)/STO-3G is 10 qubits and 252 terms through the other backends. Note
    that matching the term count alone is NOT sufficient evidence of a correct
    convention -- six ERI permutations give 252 terms and one wrong permutation gave
    252 while being wrong by 3.5e-2 Ha in the energy. The energy check below is the
    real gate; this one guards the plumbing.
    """
    pytest.importorskip("pyscf")
    from mqs_molecule_generation.chem.molecules import get_molecule

    cell = enumerate_sweep([get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[10])[0]
    result = build_hamiltonian(cell, method="pyscf_symmetry")
    assert result.n_qubits == 10
    assert result.n_terms_significant == 252


@pytest.mark.slow
def test_pyscf_symmetry_hamiltonian_reproduces_the_casci_energy() -> None:
    """The physics gate: the qubit Hamiltonian's spectrum must contain PySCF's CASCI
    ground-state energy. This is what pinned the ERI permutation."""
    pytest.importorskip("pyscf")
    import numpy as np
    import pennylane as qml
    from pyscf import gto, mcscf, scf

    from mqs_molecule_generation.chem.geometry import to_bohr
    from mqs_molecule_generation.chem.hamiltonian import _pyscf_symmetry_builder
    from mqs_molecule_generation.chem.molecules import get_molecule

    symbols, angstrom = get_molecule("H2O").geometry(unit="angstrom")
    molecule = gto.M(
        atom=[(s, tuple(c)) for s, c in zip(symbols, angstrom, strict=True)],
        basis="sto-3g", cart=True, verbose=0,
    )
    mean_field = scf.RHF(molecule)
    mean_field.conv_tol = 1e-9
    mean_field.kernel()
    reference = mcscf.CASCI(mean_field, 5, 6).kernel()[0]

    hamiltonian, n_qubits = _pyscf_symmetry_builder(
        symbols, to_bohr(angstrom), "sto-3g", 0, 1, 6, 5, "jordan_wigner", False
    )
    eigenvalues = np.linalg.eigvalsh(qml.matrix(hamiltonian, wire_order=range(n_qubits)))
    assert float(np.min(np.abs(eigenvalues - reference))) < 1e-7


@pytest.mark.slow
def test_pyscf_symmetry_fixes_fe2s2s_orbital_gauge() -> None:
    """THE payoff. The reportable quantities become exactly reproducible.

    Through openfermion the same Fe2S2 cell gave 5806-14026 significant terms across
    runs (73% spread). Symmetry-adapted, the significant count and the core-free
    1-norm are identical run to run, with threads unpinned. Only the RAW count still
    carries a few terms of numerical noise, which is what the cutoff is for.
    """
    pytest.importorskip("pyscf")
    from mqs_molecule_generation.chem.molecules import get_molecule

    cell = enumerate_sweep(
        [get_molecule("Fe2S2")], bases=["sto-3g"], qubit_budgets=[22]
    )[0]
    runs = [build_hamiltonian(cell, method="pyscf_symmetry") for _ in range(3)]
    assert len({r.n_terms_significant for r in runs}) == 1, [
        r.n_terms_significant for r in runs
    ]
    assert len({round(r.coefficient_one_norm_core_free or 0.0, 6) for r in runs}) == 1
    assert all(r.n_qubits == 22 for r in runs)
