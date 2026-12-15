"""Electronic-structure benchmark track (Phase 2b) -- SEPARATE from the generative pipeline.

This subpackage exists because the Phase 2 brief mixes two computations that have
nothing to do with each other:

  1. The generative pipeline (everything else in this repo): MOSES SMILES -> VAE
     encoder -> latent vectors -> (Q)GAN in latent space -> decode -> V/U/N, SA,
     IntDiv, Z0. Here "qubit budget" means the quantum generator's ``n_qb``, and
     D_l = readout_dim(n_qb, readout) must equal the VAE's d_z. No Hamiltonian,
     no basis set, no active space appears anywhere in it.

  2. This track: Hamiltonian construction and qubit-resource scaling for the
     molecules of the PennyLane "Top 20 molecules for quantum computing" list
     (Jahangiri, Guala, Azad, Arrazola, 2024). Here "basis set" and "active
     space" are the knobs that determine how many qubits a molecule needs, and
     "qubit budget" is a CEILING on the resulting register size.

Basis sets and active spaces have no defined meaning for a GAN sampling a VAE
latent space, so they live only here. Nothing in this subpackage imports the
training, models, or metrics packages, and nothing there imports this -- the
separation is enforced by a test (``test_chem_isolation``).

What this track measures is resource scaling, not drug-likeness: V/U/N are
undefined for FeMoco. Tier A's role in the brief is the opposite one -- it is
where V/U/N ceilings are established, and those come from the generative track
on drug-like DATASETS, not from the seven Top-20 organics (seven molecules is
not a trainable distribution). See docs/benchmark_tiers.md.
"""

from __future__ import annotations

from mqs_molecule_generation.chem.active_space import (
    ActiveSpace,
    ActiveSpaceError,
    QubitMapping,
    largest_active_space_within,
    n_qubits_for,
)
from mqs_molecule_generation.chem.basis import (
    BASIS_SETS,
    BasisSetError,
    n_basis_functions,
    n_spin_orbitals,
)
from mqs_molecule_generation.chem.molecules import (
    TIER_A,
    TIER_B,
    TIER_C,
    TIER_C_UNREACHABLE,
    TIERS,
    MoleculeSpec,
    Tier,
    get_molecule,
    missing_inputs,
    molecules_in_tier,
)
from mqs_molecule_generation.chem.resources import ResourceReport
from mqs_molecule_generation.chem.sweep import SweepCell, enumerate_sweep

__all__ = [
    "BASIS_SETS",
    "TIERS",
    "TIER_A",
    "TIER_B",
    "TIER_C",
    "TIER_C_UNREACHABLE",
    "ActiveSpace",
    "ActiveSpaceError",
    "BasisSetError",
    "MoleculeSpec",
    "QubitMapping",
    "ResourceReport",
    "SweepCell",
    "Tier",
    "enumerate_sweep",
    "get_molecule",
    "largest_active_space_within",
    "missing_inputs",
    "molecules_in_tier",
    "n_basis_functions",
    "n_qubits_for",
    "n_spin_orbitals",
]
