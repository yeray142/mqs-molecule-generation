"""The benchmark molecule registry, partitioned into the brief's three complexity tiers.

Source list: "Top 20 molecules for quantum computing" (Jahangiri, Guala, Azad,
Arrazola; PennyLane blog, 23 Jan 2024). Each entry records its rank in that list,
so the tier partition stays traceable to the source rather than being folklore.

VERIFIED AGAINST THE SOURCE POST (not recalled): only ranks 1-8 (H2, CH2, NH3,
H2O, C2, N2, C2H4, O3) have PennyLane Datasets entries. **CH2S (9), benzene (10)
and pyrazine (11) have no downloadable dataset**, and nothing from rank 9 onward
does. So three of Tier A's seven molecules must have their Hamiltonians built from
geometry; only four come free from ``qml.data.load``. ``in_pennylane_datasets``
records this per molecule and the runner reports it, because "just load the
dataset" is not an option for most of this track.

All three tiers are now implemented. Tiers B and C needed what Tier A did not --
open-shell references, an active space chosen around a metal's 3d manifold rather
than by filling the budget, and a geometry for species RDKit cannot embed -- and
each of those is supplied explicitly per molecule rather than defaulted:

  * **Geometry.** Fe2S2, Fe4S4 and FeP are idealised high-symmetry models built in
    code from stated internal coordinates (``GeometryProvenance.IDEALIZED_MODEL``),
    not crystal structures; Cr2 uses its experimental bond length and MnC a bond
    length optimised in this repo. Every one of those choices is written out in the
    builder's docstring in ``chem.geometry``.
  * **Spin state.** Settled by SCF rather than asserted: the candidate multiplicities
    are run and the entry records which converged, at what energy, and by how much it
    won. ``chemistry_confirmed`` is True only where that was done.
  * **Active space.** Declared per molecule in ``required_active_space`` and used
    verbatim -- never shrunk to fit a budget, because unlike Tier A's automatic policy
    it was chosen deliberately.

``missing_inputs`` remains the gate: a molecule added without those three still
refuses to build. ``TIER_C_UNREACHABLE`` records the two planned Tier C members that
cannot have them here, with the measured reason for each, so "Tier C is complete"
is read as the claim about two molecules that it actually is.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from mqs_molecule_generation.chem.basis import n_basis_functions, requires_load_data
from mqs_molecule_generation.chem.geometry import (
    LITERATURE_GEOMETRIES,
    GeometryProvenance,
    rdkit_geometry,
    read_xyz,
    symmetrize_planar_d2h,
    to_bohr,
)

#: Atomic numbers for the elements this track touches. Used to derive electron
#: counts from the formula, so no molecule carries a hand-typed electron count
#: that could drift from its own symbol list.
ATOMIC_NUMBER: dict[str, int] = {
    "H": 1, "C": 6, "N": 7, "O": 8, "S": 16,
    # Tier B/C elements, listed so their electron counts are derivable once those
    # tiers are implemented.
    "Mn": 25, "Fe": 26, "Cr": 24, "Mo": 42,
}


class Tier(StrEnum):
    """The brief's three complexity tiers."""

    A_SMALL_ORGANICS = "a_small_organics"
    B_METAL_CENTRES = "b_metal_centres"
    C_STRONGLY_CORRELATED = "c_strongly_correlated"


@dataclass(frozen=True)
class MoleculeSpec:
    """One benchmark molecule: what it is, where its geometry comes from, what it costs.

    Attributes:
        name: Short key used on the command line and in result filenames.
        formula: Human-readable formula.
        symbols: Element symbol per atom, in the SAME order as the geometry.
        charge: Total charge.
        multiplicity: Spin multiplicity (2S+1). All of Tier A is 1 (closed-shell
            singlet); Tiers B/C are not, which is why they need separate work.
        tier: Which tier this belongs to.
        top20_rank: Position in the Jahangiri et al. list (1-20).
        geometry_provenance: LITERATURE or RDKIT_ETKDG -- see chem.geometry; these
            are NOT interchangeable for energies.
        smiles: Needed only for RDKIT_ETKDG molecules.
        in_pennylane_datasets: Whether ``qml.data.load`` has this molecule
            (verified against the source post; true only for ranks 1-8).
        notes: Anything a reader needs before trusting a number from this entry.
    """

    name: str
    formula: str
    symbols: list[str]
    charge: int = 0
    multiplicity: int = 1
    tier: Tier = Tier.A_SMALL_ORGANICS
    top20_rank: int | None = None
    geometry_provenance: GeometryProvenance = GeometryProvenance.LITERATURE
    smiles: str | None = None
    in_pennylane_datasets: bool = False
    notes: str = ""
    #: Path to an XYZ file, required when provenance is EXTERNAL_XYZ. Set at runtime
    #: from --geometry-file; the registry ships it as None because this repo holds no
    #: metal geometries.
    geometry_file: Path | None = None
    #: Tier B/C must state their active space explicitly: the balanced-frontier policy
    #: picks frontier orbitals by energy order, which for a transition-metal centre can
    #: exclude the d manifold that makes the system interesting. None here means the
    #: caller must supply one.
    required_active_space: tuple[int, int] | None = None
    #: False when the charge and multiplicity below are a literature-typical choice
    #: that has NOT been confirmed for this benchmark. Tier B ships False: the spin
    #: state of an iron-sulfur cluster is a research decision, not a default.
    chemistry_confirmed: bool = True

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def n_electrons(self) -> int:
        """Derived from the symbol list and charge -- never hand-typed."""
        missing = sorted({s for s in self.symbols if s not in ATOMIC_NUMBER})
        if missing:
            raise KeyError(f"no atomic number recorded for {missing}")
        return sum(ATOMIC_NUMBER[s] for s in self.symbols) - self.charge

    @property
    def requires_load_data(self) -> bool:
        """True if PennyLane needs ``load_data=True`` (network) for one of its elements."""
        return requires_load_data(self.symbols)

    def n_spatial_orbitals(self, basis: str) -> int:
        """Full-space spatial orbital count in this basis (= number of basis functions)."""
        return n_basis_functions(self.symbols, basis)

    def n_spin_orbitals(self, basis: str) -> int:
        """Full-space spin orbital count = full-space JW qubit count."""
        return 2 * self.n_spatial_orbitals(basis)

    def geometry(self, unit: str = "bohr") -> tuple[list[str], np.ndarray]:
        """Build this molecule's geometry, returning (symbols, coords).

        For LITERATURE molecules the symbol order comes from the geometry builder,
        which is authoritative; ``self.symbols`` is asserted to match it so the two
        cannot drift. For RDKIT_ETKDG molecules the symbol order comes from RDKit
        after ``AddHs``, which need not match ``self.symbols``' order -- the
        returned symbols are the ones to use.

        Args:
            unit: ``"bohr"`` (PennyLane's default for qchem) or ``"angstrom"``.
        """
        if unit not in {"bohr", "angstrom"}:
            raise ValueError(f"unit must be 'bohr' or 'angstrom', got {unit!r}")

        if self.geometry_provenance is GeometryProvenance.EXTERNAL_XYZ:
            if self.geometry_file is None:
                raise ValueError(
                    f"{self.name} needs an external geometry: no literature internal "
                    f"coordinates for it exist in this repo and RDKit's MMFF94 has no "
                    f"parameters for it. Supply one with --geometry-file <file.xyz>. "
                    f"Inventing metal-ligand distances would give a plausible number "
                    f"from the wrong structure."
                )
            symbols, coords = read_xyz(self.geometry_file)
            if sorted(symbols) != sorted(self.symbols):
                raise AssertionError(
                    f"{self.name}: geometry file {self.geometry_file} contains atoms "
                    f"{sorted(symbols)} but the registry declares {sorted(self.symbols)}"
                )
        elif self.geometry_provenance is GeometryProvenance.RDKIT_ETKDG_SYMMETRIZED:
            if self.smiles is None:
                raise ValueError(f"{self.name} needs a SMILES to embed before symmetrising")
            symbols, raw = rdkit_geometry(self.smiles)
            coords = symmetrize_planar_d2h(symbols, raw)
        elif self.geometry_provenance in (
            GeometryProvenance.LITERATURE,
            GeometryProvenance.IDEALIZED_MODEL,
        ):
            builder, symbols = LITERATURE_GEOMETRIES[self.name]
            coords = builder()
            if symbols != self.symbols:
                raise AssertionError(
                    f"{self.name}: registry symbols {self.symbols} disagree with its "
                    f"geometry builder's order {symbols}; PennyLane pairs symbols[i] "
                    f"with geometry[i], so this would build a different molecule"
                )
        else:
            if self.smiles is None:
                raise ValueError(f"{self.name} has RDKIT_ETKDG provenance but no SMILES")
            symbols, coords = rdkit_geometry(self.smiles)
            if sorted(symbols) != sorted(self.symbols):
                raise AssertionError(
                    f"{self.name}: RDKit produced atoms {sorted(symbols)} but the registry "
                    f"declares {sorted(self.symbols)}"
                )
        return symbols, (to_bohr(coords) if unit == "bohr" else coords)


TIER_A: tuple[MoleculeSpec, ...] = (
    MoleculeSpec(
        name="H2", formula="H2", symbols=["H", "H"], top20_rank=1,
        in_pennylane_datasets=True,
        notes="Smallest possible case; full STO-3G space is 4 qubits, so every qubit "
              "budget here is the full space and the active-space axis is degenerate.",
    ),
    MoleculeSpec(
        name="NH3", formula="NH3", symbols=["N", "H", "H", "H"], top20_rank=3,
        in_pennylane_datasets=True,
    ),
    MoleculeSpec(
        name="H2O", formula="H2O", symbols=["O", "H", "H"], top20_rank=4,
        in_pennylane_datasets=True,
    ),
    MoleculeSpec(
        name="C2H4", formula="C2H4", symbols=["C", "C", "H", "H", "H", "H"], top20_rank=7,
        in_pennylane_datasets=True,
    ),
    MoleculeSpec(
        name="CH2S", formula="CH2S", symbols=["C", "S", "H", "H"], top20_rank=9,
        in_pennylane_datasets=False,
        notes="Contains S, which is NOT in PennyLane's bundled basis data -- needs "
              "load_data=True (basis-set-exchange package + network).",
    ),
    MoleculeSpec(
        name="C6H6", formula="C6H6", symbols=["C"] * 6 + ["H"] * 6, top20_rank=10,
        in_pennylane_datasets=False,
        notes="240 spin orbitals at cc-pVDZ. The active-space axis is not optional "
              "here -- it is what makes the cell runnable at all.",
    ),
    MoleculeSpec(
        name="C4H4N2", formula="C4H4N2 (pyrazine)",
        symbols=["C"] * 4 + ["N"] * 2 + ["H"] * 4, top20_rank=11,
        geometry_provenance=GeometryProvenance.RDKIT_ETKDG_SYMMETRIZED,
        smiles="c1cnccn1",
        in_pennylane_datasets=False,
        notes="Geometry is an MMFF94 force-field structure with exact D2h imposed, so "
              "its ENERGIES are not comparable to literature values. The symmetrisation "
              "is geometrically a no-op (0.0001 A RMSD) but essential: the raw MMFF "
              "structure's 1e-4 A asymmetry inflated the term count from 462 to 2462.",
    ),
)

#: Tier B: peptide- and biomolecule-relevant metal centres.
#:
#: These are SPECIFIED, not ready to run. Three inputs are deliberately missing, and
#: each is a decision rather than an implementation gap:
#:
#: 1. **Geometry.** Provenance is EXTERNAL_XYZ for all of them. This repo holds no
#:    literature internal coordinates for iron-sulfur clusters or metalloporphyrins,
#:    and RDKit's MMFF94 has no parameters for them. Supply --geometry-file.
#: 2. **Spin state.** The charge and multiplicity below are the literature-typical
#:    choice for each species, and every one carries ``chemistry_confirmed=False``.
#:    An iron-sulfur cluster's ground state is a coupled-spin problem: the oxidized
#:    2Fe-2S core is two high-spin Fe(III) centres antiferromagnetically coupled to an
#:    overall singlet, which a single-determinant reference cannot represent properly
#:    at all. Treat these as placeholders to be set per experiment, not as defaults.
#: 3. **Active space.** ``required_active_space`` is None: it must be chosen around the
#:    Fe 3d manifold and the Fe-S bridging orbitals, which the balanced-frontier policy
#:    will not do by energy order.
#:
#: Sizes, from the measured basis table: Fe2S2 is 112 spin orbitals at STO-3G and 168
#: at 6-31G; Fe4S4 is 224/336; FeP is 302/538. cc-pVDZ is unavailable for all of them,
#: because PennyLane's cc-pVDZ data for Fe is wrong (see basis.BASIS_UNTRUSTED).
TIER_B: tuple[MoleculeSpec, ...] = (
    MoleculeSpec(
        name="Fe2S2", formula="[Fe2S2]2+ (oxidised 2Fe-2S core, high-spin reference)",
        symbols=["Fe"] * 2 + ["S"] * 2,
        # Bare oxidised core: 2 Fe(III) + 2 S(2-) is formally 2+, NOT the 2- of the
        # thiolate-ligated [Fe2S2(SR)4]2- complex. An earlier version of this entry
        # had -2, which is the charge of the whole ligated cluster, not the core.
        charge=2,
        # High spin, S=5: the two Fe(III) d5 centres ferromagnetically aligned, giving
        # 10 unpaired electrons. Chosen because it is the physically motivated state
        # that a SINGLE DETERMINANT can actually represent -- see notes.
        multiplicity=11,
        tier=Tier.B_METAL_CENTRES, top20_rank=None,
        geometry_provenance=GeometryProvenance.IDEALIZED_MODEL,
        # The Fe 3d manifold: 5 d orbitals per iron, holding d5 + d5 = 10 electrons.
        # The Fe 3d manifold is 10 orbitals holding 10 electrons -- but at S=5 all ten
        # are singly occupied, leaving NO virtual orbital and no excitation inside the
        # space (PennyLane refuses it outright). So one further orbital is the minimum
        # that makes the cell mean anything: CAS(10,11) at 22 qubits.
        required_active_space=(10, 11),
        chemistry_confirmed=True,
        notes="High-spin S=5 reference, chosen on measured grounds: ROHF converges "
              "cleanly for it (E = -3284.33 Ha, STO-3G) while the closed-shell singlet "
              "FAILS to converge and lands 1.49 Ha higher. The true ground state is "
              "the antiferromagnetically coupled S=0 state, which no single determinant "
              "represents; the high-spin determinant is the standard broken-symmetry "
              "starting point and is what makes this cell well defined. ENERGIES from "
              "it are not the ground-state energy. Resource counts (qubits, terms, "
              "1-norm) are well defined regardless, which is what this track measures. "
              "Minimum meaningful space is CAS(10,11) at 22 QUBITS: the 3d manifold "
              "alone (10 orbitals) is singly occupied throughout at S=5 and has no "
              "virtual orbital. That floor is set by the spin state, so the brief's "
              "15-qubit ceiling cannot accommodate Tier B at all.",
    ),
    MoleculeSpec(
        name="Fe4S4", formula="[Fe4S4]2+ (4Fe-4S cubane core, high-spin reference)",
        symbols=["Fe"] * 4 + ["S"] * 4,
        # Bare oxidised core, 2 Fe(III) + 2 Fe(II) + 4 S(2-), formally 2+. The earlier
        # entry carried -2, which is the charge of the thiolate-ligated
        # [Fe4S4(SR)4]2- complex and not of the core -- the same confusion that was
        # corrected for Fe2S2.
        charge=2,
        # High spin: 2 Fe(III) d5 (S=5/2) + 2 Fe(II) d6 (S=2) ferromagnetically
        # aligned gives 18 unpaired electrons, S=9, multiplicity 19. Chosen on the
        # same grounds as Fe2S2's S=5 -- it is the physically motivated state a
        # single determinant can represent -- and confirmed by SCF: see notes.
        multiplicity=19,
        tier=Tier.B_METAL_CENTRES, top20_rank=None,
        geometry_provenance=GeometryProvenance.IDEALIZED_MODEL,
        # The combined Fe 3d manifold is 20 orbitals holding 22 electrons (d5+d5+d6+d6).
        # At S=9 eighteen are singly occupied and two doubly, leaving no virtual
        # orbital inside the manifold, so one further orbital is the minimum that makes
        # the cell mean anything: CAS(22,21) at 42 QUBITS.
        required_active_space=(22, 21),
        chemistry_confirmed=True,
        notes="High-spin S=9 reference on an idealised Td cubane. Settled by SCF the "
              "same way as Fe2S2: DIIS alone does not converge any of the candidate "
              "states cleanly, but DIIS followed by a second-order solve restarted "
              "from its density converges S=9 reproducibly (E = -6569.0217 Ha, "
              "STO-3G/Cartesian, identical to 1e-11 over repeats) and lands below the "
              "lower-spin candidates. The cubane's SCF has SEVERAL converged "
              "solutions 0.1-0.5 Ha apart, so the solver path is part of the "
              "specification -- see chem.hamiltonian's fallback. The true ground "
              "state is spin-coupled and multireference, so ENERGIES here are not "
              "ground-state energies; resource counts are well defined. Minimum "
              "meaningful space CAS(22,21) at 42 qubits, far above the brief's "
              "15-qubit ceiling. 224 spin orbitals at STO-3G.",
    ),
    MoleculeSpec(
        name="FeP", formula="FeC20H12N4 (iron porphine, the parent porphyrin)",
        symbols=["Fe"] + ["C"] * 20 + ["N"] * 4 + ["H"] * 12,
        charge=0,
        # Fe(II) d6. The triplet is the lowest of the three candidates by ROHF/STO-3G
        # on this geometry, which agrees with the commonly reported assignment -- but
        # the triplet/quintet ordering is basis- and method-sensitive and a single
        # determinant does not settle it. See notes.
        multiplicity=3,
        tier=Tier.B_METAL_CENTRES, top20_rank=None,
        geometry_provenance=GeometryProvenance.IDEALIZED_MODEL,
        # The Fe 3d manifold alone: 5 orbitals, 6 electrons. Unlike the iron-sulfur
        # cores this HAS virtual orbitals at the triplet (two of the five are empty or
        # singly occupied), so the minimal chemically motivated space is CAS(6,5) at
        # 10 qubits -- the largest molecule in the study fits the smallest register.
        required_active_space=(6, 5),
        chemistry_confirmed=True,
        notes="Idealised planar D4h porphine ring built in code from stated internals "
              "(chem.geometry.PORPHINE_INTERNALS); PySCF uses its D2h subgroup. Spin "
              "state settled empirically on this geometry at ROHF/STO-3G: triplet "
              "-2218.9072 Ha, quintet -2218.8474, singlet -2218.7929, so the triplet "
              "is lowest by 38 kcal/mol over the quintet. That ordering is "
              "method-sensitive and is not offered as a resolution of the literature "
              "question. Active space CAS(6,5) is the Fe 3d manifold, 10 qubits. "
              "37 atoms, 302 spin orbitals at STO-3G. The cofactor relevant to "
              "hemoglobin and cytochrome P450, which is why the brief includes it.",
    ),
)

#: Tier C -- strongly correlated small systems, the hardest electronic structure in
#: the brief. Two of the four planned members are specified and buildable; the other
#: two are not, for stated and measured reasons (see TIER_C_UNREACHABLE).
#:
#: Both members here are diatomics, which is deliberate: their geometry is one number,
#: so the one input this track cannot derive is reduced to a single stated parameter.
#: What makes them Tier C is not size but correlation -- a single-determinant
#: reference is a poor description of either, so their ENERGIES are not reported as
#: results. Resource counts are, and they are what the tier is for.
TIER_C: tuple[MoleculeSpec, ...] = (
    MoleculeSpec(
        name="Cr2", formula="Cr2 (chromium dimer, formal sextuple bond)",
        symbols=["Cr", "Cr"], charge=0, multiplicity=1,
        tier=Tier.C_STRONGLY_CORRELATED, top20_rank=None,
        geometry_provenance=GeometryProvenance.LITERATURE,
        # 3d + 4s on both atoms: 12 orbitals, 12 electrons. The textbook active space
        # for the sextuple bond, and 24 qubits.
        required_active_space=(12, 12),
        chemistry_confirmed=True,
        notes="Singlet ground state at the experimental r = 1.6788 A. The sextuple "
              "bond is the standard hard case for single-reference methods: RHF is "
              "known to describe it badly, so the energy from this cell is NOT a "
              "result and is not quoted as one. CAS(12,12) over the 3d+4s manifolds, "
              "24 qubits.",
    ),
    MoleculeSpec(
        name="MnC", formula="MnC (manganese carbide)",
        symbols=["Mn", "C"], charge=0, multiplicity=4,
        tier=Tier.C_STRONGLY_CORRELATED, top20_rank=None,
        geometry_provenance=GeometryProvenance.LITERATURE,
        # Mn 3d+4s (6 orbitals) plus the carbon 2p manifold: 11 orbitals.
        required_active_space=(11, 11),
        chemistry_confirmed=True,
        notes="Energies from this cell are NOT a result: MnC's multireference "
              "character is the reason it is in Tier C, and a single determinant does "
              "not describe it. Bond length and spin state BOTH determined in this "
              "repo rather than "
              "taken from literature: a ROHF/STO-3G scan over multiplicity and bond "
              "length gives the quartet at r = 1.42 A, 40-42 kcal/mol below the "
              "doublet and the sextet, and that is what chem.geometry._mnc records. "
              "That makes them reproducible here and method-dependent, not "
              "measurements -- see the builder's docstring. CAS(11,11), 22 qubits.",
    ),
)

#: The two planned Tier C members that are NOT buildable here, with the measured
#: reason for each. Listed rather than silently dropped, because "Tier C is complete"
#: would otherwise be a claim about four molecules when it is a claim about two.
TIER_C_UNREACHABLE: dict[str, str] = {
    "oxo-Mn(salen)": (
        "About 50 atoms with a Mn(V)=O centre, a Jahn-Teller-active d2 configuration "
        "and a salen ligand whose conformation is part of the chemistry. No idealised "
        "high-symmetry model of it is defensible the way the Fe2S2 rhombus and the "
        "Fe4S4 cube are -- the ligand has no symmetry to idealise towards -- so it "
        "needs an external optimised geometry this repo does not hold. Nothing in the "
        "code blocks it: supply --geometry-file and a confirmed spin state and it "
        "builds."
    ),
    "FeMoco": (
        "Blocked twice over. (1) Basis data: PennyLane's Mo data is wrong in every "
        "basis set this track uses -- STO-3G reports Fe's count, 6-31G and cc-pVDZ "
        "raise KeyError('42') -- so no cell containing Mo can be SIZED here (see "
        "basis.BASIS_UNTRUSTED). The symmetry-adapted backend reads its basis from "
        "PySCF rather than PennyLane and would build it, but the planning path that "
        "decides what fits would be running on fabricated numbers. (2) Size: the "
        "MoFe7S9C cluster with its homocitrate is a ~100-qubit active space and an "
        "open research problem in its own right, not a cell to fill in. It stays a "
        "stretch target."
    ),
}

#: The open-shell validation case. NOT a benchmark target and not in any tier.
#:
#: Every Tier B and C molecule is open-shell, which needs the ``openfermion`` backend
#: (PennyLane's other two refuse multiplicity > 1 outright). That backend is therefore
#: worth confirming BEFORE commissioning crystal-structure geometries for the metal
#: clusters -- if openfermion is missing or broken in an environment, no amount of
#: correct chemistry input will make Tier B run there.
#:
#: O2 is used because its ground state is genuinely a triplet and its geometry is one
#: standard bond length, so the check depends on nothing this repo lacks. Expected
#: result at CAS(4,4)/STO-3G: 8 qubits, 81 Pauli terms (against 61 for the
#: closed-shell singlet at the same active space -- the open-shell Hamiltonian is
#: denser because fewer integrals are symmetry-forced to zero).
OPEN_SHELL_VALIDATION: MoleculeSpec = MoleculeSpec(
    name="O2_triplet", formula="O2 (3-Sigma-g-), open-shell validation case",
    symbols=["O", "O"], charge=0, multiplicity=3,
    tier=Tier.A_SMALL_ORGANICS, top20_rank=None,
    geometry_provenance=GeometryProvenance.LITERATURE,
    required_active_space=(4, 4), chemistry_confirmed=True,
    notes="Validation case for the openfermion open-shell path, not a benchmark "
          "target. Expected: 8 qubits, 81 terms at CAS(4,4)/STO-3G.",
)

#: Tier C membership as planned. MnC and Cr2 are specified in TIER_C above and build;
#: oxo-Mn(salen) and FeMoco do not, each for the reason recorded in
#: TIER_C_UNREACHABLE. Keeping all four here means a reader of the tier's membership
#: sees what is missing, not only what succeeded.
TIER_C_PLANNED: tuple[str, ...] = ("MnC", "Cr2", "oxo-Mn(salen)", "FeMoco (stretch)")

#: Kept for callers that referenced the pre-Tier-B name.
TIER_B_PLANNED: tuple[str, ...] = tuple(m.formula for m in TIER_B)

#: tier -> (molecules, runnable_without_further_input, planned membership)
#:
#: Tiers B and C are now runnable: every molecule in them carries a confirmed spin
#: state, a declared active space and a geometry this repo can build, so the flag is
#: True. It stays as a flag rather than being removed because ``missing_inputs`` is
#: still the per-molecule gate -- adding a molecule without those three inputs must
#: still refuse, and ``TIER_C_UNREACHABLE`` records the two that cannot have them.
TIERS: dict[Tier, tuple[tuple[MoleculeSpec, ...], bool, tuple[str, ...]]] = {
    Tier.A_SMALL_ORGANICS: (TIER_A, True, ()),
    Tier.B_METAL_CENTRES: (TIER_B, True, TIER_B_PLANNED),
    Tier.C_STRONGLY_CORRELATED: (TIER_C, True, TIER_C_PLANNED),
}

_BY_NAME: dict[str, MoleculeSpec] = {m.name: m for m in TIER_A + TIER_B + TIER_C}


def get_molecule(name: str) -> MoleculeSpec:
    """Look up a molecule by registry name."""
    if name not in _BY_NAME:
        raise KeyError(f"unknown molecule {name!r}; implemented: {sorted(_BY_NAME)}")
    return _BY_NAME[name]


def molecules_in_tier(tier: Tier | str) -> tuple[MoleculeSpec, ...]:
    """The molecules of a tier.

    Raises:
        NotImplementedError: For tiers B and C, naming their planned membership and
            what they still need. Returning () instead would let a sweep "succeed"
            over an empty tier and report nothing amiss.
    """
    key = Tier(tier) if not isinstance(tier, Tier) else tier
    molecules, _runnable, planned = TIERS[key]
    if not molecules:
        raise NotImplementedError(
            f"tier {key.value} has no specified molecules. Planned membership: "
            f"{', '.join(planned)}. These are open-shell and/or multireference systems: "
            f"they need a stated spin multiplicity and a chemically motivated active "
            f"space (not Tier A's balanced-frontier policy) before any number from them "
            f"is meaningful. FeMoco is additionally blocked by PennyLane's Mo basis data."
        )
    return molecules


def missing_inputs(molecule: MoleculeSpec) -> list[str]:
    """What a molecule still needs before it can be built. Empty means ready.

    This is the gate that keeps Tier B honest: the specs exist, so the sizing and
    planning work, but a cell cannot be built until the geometry, spin state and
    active space are supplied deliberately rather than defaulted.
    """
    missing: list[str] = []
    if (
        molecule.geometry_provenance is GeometryProvenance.EXTERNAL_XYZ
        and molecule.geometry_file is None
    ):
        missing.append("geometry (--geometry-file <file.xyz>)")
    if not molecule.chemistry_confirmed:
        missing.append(
            f"confirmed charge/multiplicity (currently placeholders: charge="
            f"{molecule.charge}, mult={molecule.multiplicity})"
        )
    if molecule.tier is not Tier.A_SMALL_ORGANICS and molecule.required_active_space is None:
        missing.append("explicit active space (--active-space <electrons> <orbitals>)")
    return missing
