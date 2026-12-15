"""Resource reports: the budget/realised distinction, serialisation, and isolation.

``test_chem_track_does_not_import_the_generative_pipeline`` is the one that keeps
this phase honest: the whole justification for a separate ``chem`` subpackage is
that electronic structure and latent-space generation are unrelated computations,
and an import creeping between them would quietly undo that.
"""

from __future__ import annotations

import csv
import json

import pytest

from mqs_molecule_generation.chem.hamiltonian import HamiltonianResult
from mqs_molecule_generation.chem.molecules import TIER_A, get_molecule
from mqs_molecule_generation.chem.resources import ResourceReport, write_table
from mqs_molecule_generation.chem.sweep import enumerate_sweep


def a_cell(molecule: str = "C6H6", basis: str = "cc-pvdz", budget: int = 15):
    return enumerate_sweep([get_molecule(molecule)], bases=[basis], qubit_budgets=[budget])[0]


def test_report_keeps_budget_and_realised_apart() -> None:
    """The pair that stops a table implying a 15-qubit run that used 14."""
    cell = a_cell()
    report = ResourceReport.from_cell(cell)
    assert report.qubit_budget == 15
    assert report.n_qubits == 14
    assert report.qubit_budget != report.n_qubits


def test_report_records_the_full_space_alongside_the_active_one() -> None:
    report = ResourceReport.from_cell(a_cell())
    assert report.n_spin_orbitals_full == 240
    assert report.active_orbitals == 7
    assert report.is_full_space is False


def test_active_space_fraction_is_the_honest_caveat() -> None:
    """14 of benzene/cc-pVDZ's 240 spin orbitals is under 6% of the space."""
    report = ResourceReport.from_cell(a_cell())
    assert report.active_space_fraction == pytest.approx(14 / 240)
    assert report.active_space_fraction < 0.06


def test_full_space_cell_reports_fraction_one() -> None:
    report = ResourceReport.from_cell(a_cell("H2", "sto-3g", 10))
    assert report.is_full_space is True
    assert report.active_space_fraction == pytest.approx(1.0)


def test_report_carries_geometry_provenance() -> None:
    """A force-field geometry must be visible in the result, not just in the code."""
    assert ResourceReport.from_cell(a_cell("C4H4N2", "sto-3g", 10)).geometry_provenance == (
        "rdkit_etkdg_symmetrized"
    )
    assert ResourceReport.from_cell(a_cell("H2O", "sto-3g", 10)).geometry_provenance == (
        "literature"
    )


def test_report_carries_dataset_and_download_flags() -> None:
    ch2s = ResourceReport.from_cell(a_cell("CH2S", "sto-3g", 10))
    assert ch2s.in_pennylane_datasets is False
    assert ch2s.requires_load_data is True

    water = ResourceReport.from_cell(a_cell("H2O", "sto-3g", 10))
    assert water.in_pennylane_datasets is True
    assert water.requires_load_data is False


def test_report_merges_a_build_result() -> None:
    result = HamiltonianResult(
        n_qubits=14, n_terms=1234, build_seconds=9.5, coefficient_one_norm=42.0
    )
    report = ResourceReport.from_cell(a_cell(), result, pennylane_version="0.45.1")
    assert (report.n_terms, report.build_seconds) == (1234, 9.5)
    assert report.coefficient_one_norm == 42.0
    assert report.pennylane_version == "0.45.1"


def test_report_without_a_build_has_no_cost_numbers() -> None:
    report = ResourceReport.from_cell(a_cell())
    assert report.n_terms is None
    assert report.build_seconds is None
    assert report.n_qubits is not None, "the PREDICTED qubit count is still known"


def test_skipped_cell_reports_its_reason() -> None:
    cells = enumerate_sweep(
        [get_molecule("H2O")], bases=["sto-3g"], qubit_budgets=[5], active_orbital_sizes=[5]
    )
    report = ResourceReport.from_cell(cells[0])
    assert report.skip_reason is not None
    assert report.n_qubits is None
    assert report.active_orbitals is None


# ------------------------------------------------------------------------ serialisation


def test_report_is_json_serialisable(tmp_path) -> None:
    report = ResourceReport.from_cell(a_cell())
    path = report.write_json(tmp_path)
    loaded = json.loads(path.read_text())
    assert loaded["cell_id"] == report.cell_id
    assert loaded["qubit_budget"] == 15
    assert loaded["n_qubits"] == 14


def test_json_filename_carries_the_run_metadata(tmp_path) -> None:
    """Project convention: traceability lives in the filename, not the directory."""
    report = ResourceReport.from_cell(a_cell())
    path = report.write_json(tmp_path)
    assert path.name.startswith("C6H6_cc-pvdz_budget15_CAS(")
    assert path.name.endswith(".json")


def test_table_round_trips_every_cell(tmp_path) -> None:
    reports = [ResourceReport.from_cell(c) for c in enumerate_sweep(TIER_A)]
    path = write_table(reports, tmp_path / "sweep.csv")
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(reports) == 63
    assert {r["molecule"] for r in rows} == {m.name for m in TIER_A}


def test_table_refuses_to_write_nothing(tmp_path) -> None:
    with pytest.raises(ValueError, match="no reports"):
        write_table([], tmp_path / "empty.csv")


def test_every_field_is_a_plain_type() -> None:
    """Anything exotic would break both the JSON and the CSV writer."""
    for value in ResourceReport.from_cell(a_cell()).to_dict().values():
        assert value is None or isinstance(value, (str, int, float, bool)), value


# --------------------------------------------------------------------------- isolation


def test_chem_track_does_not_import_the_generative_pipeline() -> None:
    """The separation this phase rests on, enforced rather than asserted in prose.

    If a chem module ever imports the VAE, GAN, or metrics packages, the claim that
    these are two unrelated tracks stops being true and basis sets have crept into
    the generative pipeline (or vice versa).
    """
    import pathlib

    chem_dir = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "mqs_molecule_generation" / "chem"
    )
    forbidden = ("models", "training", "metrics", "adapters", "circuits", "data")
    offenders = []
    for path in chem_dir.glob("*.py"):
        text = path.read_text()
        for package in forbidden:
            needle = f"mqs_molecule_generation.{package}"
            if needle in text:
                offenders.append(f"{path.name} imports {needle}")
    assert offenders == [], offenders


def test_generative_pipeline_does_not_import_the_chem_track() -> None:
    """And the reverse: a qubit budget in the GAN must not come to mean an orbital count."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "mqs_molecule_generation"
    offenders = []
    for package in ("models", "training", "metrics", "adapters", "circuits", "data"):
        for path in (src / package).glob("*.py"):
            if "mqs_molecule_generation.chem" in path.read_text():
                offenders.append(f"{package}/{path.name}")
    assert offenders == [], offenders
