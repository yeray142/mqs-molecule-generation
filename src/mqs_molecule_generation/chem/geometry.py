"""Molecular geometries, built from stated internal coordinates with explicit provenance.

Geometry is the one input to this track that cannot be derived from the molecule's
formula, and a wrong geometry produces a plausible-looking energy that is simply
wrong. So every geometry here carries a ``GeometryProvenance`` saying where it came
from, and the two provenances mean materially different things:

  * ``LITERATURE`` -- built from experimental bond lengths/angles quoted in the
    constant's own comment. These are standard reference values; they are cited
    inline, but note they were NOT re-verified against the primary source in the
    session that wrote this file, so treat the citation as "where to check", not
    as "already checked".
  * ``RDKIT_ETKDG`` -- generated from SMILES with RDKit's ETKDG embedding plus
    MMFF94 optimisation, at a FIXED random seed so it is reproducible. This is a
    force-field geometry, not an experimental or optimised-at-this-basis one.
    **Energies computed on an RDKIT_ETKDG geometry are not comparable to
    literature values for that molecule.** They are fine for the thing this track
    actually measures (qubit counts, Hamiltonian term counts, build time), which
    depends on the geometry only weakly or not at all.

Nothing here invents a number: a molecule whose experimental geometry this file
does not state is embedded with RDKit rather than given hand-written coordinates.

Units: PennyLane's ``molecular_hamiltonian`` takes geometry in **Bohr** by default
(``unit="bohr"``). Internal coordinates below are in Angstrom, the convention they
are published in, and converted once in ``to_bohr``. Getting this backwards
shrinks every bond by a factor of 1.89 and still "works", so ``build_geometry``
returns Angstrom and the caller converts explicitly.
"""

from __future__ import annotations

import math
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

#: CODATA 2018 Bohr radius in Angstrom; the same constant PennyLane uses internally.
BOHR_IN_ANGSTROM = 0.529177210903


class GeometryProvenance(StrEnum):
    """Where a geometry came from. See module docstring -- these are not equivalent."""

    LITERATURE = "literature"
    RDKIT_ETKDG = "rdkit_etkdg"
    #: An RDKIT_ETKDG geometry with its own point-group symmetry imposed exactly.
    #: See ``symmetrize_planar_d2h``. Geometrically this is nearly a no-op -- for
    #: pyrazine it changes every bond length by under 1e-4 A -- but it removes the
    #: residual asymmetry that otherwise inflates the Hamiltonian term count 5x.
    RDKIT_ETKDG_SYMMETRIZED = "rdkit_etkdg_symmetrized"
    #: An idealised model structure built in-code from STATED typical parameters,
    #: with exact point-group symmetry imposed by construction. Not a measured
    #: structure and not from a specific crystal determination: the parameters it
    #: uses are written out in the builder's docstring so they can be checked and
    #: changed. Energies from such a geometry are not comparable to literature
    #: values -- but Tier A established that term counts depend far more on EXACT
    #: symmetry than on geometric accuracy, which makes an idealised symmetric model
    #: a defensible, and for term counting arguably better, input than an
    #: approximate experimental structure.
    IDEALIZED_MODEL = "idealized_model"
    #: Supplied by the user as an XYZ file. The only option for Tier B/C: RDKit's
    #: MMFF94 has no parameters for iron-sulfur clusters or metalloporphyrins
    #: (``rdkit_geometry`` raises rather than returning a bad structure), and this
    #: repo holds no literature internal coordinates for them. Inventing metal-ligand
    #: distances would produce a plausible number from a wrong structure, which is
    #: worse than refusing, so these geometries must come from outside.
    EXTERNAL_XYZ = "external_xyz"


class GeometryFileError(ValueError):
    """An external geometry file that is missing, malformed, or not a physical structure."""


def to_bohr(coords_angstrom: np.ndarray) -> np.ndarray:
    """Angstrom -> Bohr, the unit PennyLane's qchem functions expect by default."""
    return np.asarray(coords_angstrom, dtype=float) / BOHR_IN_ANGSTROM


# --------------------------------------------------------------------------------------
# Literature geometries, built from internal coordinates so a test can round-trip them.
# --------------------------------------------------------------------------------------


def _h2(bond: float = 0.741) -> np.ndarray:
    """H2. r(HH) = 0.741 A (equilibrium bond length, standard reference value)."""
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]])


def _h2o(r: float = 0.9572, angle_deg: float = 104.52) -> np.ndarray:
    """H2O, C2v. r(OH) = 0.9572 A, HOH = 104.52 deg (standard experimental values)."""
    half = math.radians(angle_deg) / 2.0
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, r * math.sin(half), r * math.cos(half)],
            [0.0, -r * math.sin(half), r * math.cos(half)],
        ]
    )


def _nh3(r: float = 1.0124, angle_deg: float = 106.67) -> np.ndarray:
    """NH3, C3v. r(NH) = 1.0124 A, HNH = 106.67 deg (standard experimental values).

    The polar angle beta between each N-H bond and the C3 axis follows from the
    H-N-H angle: for three bonds at 120 deg azimuthal spacing,
        cos(HNH) = cos^2(beta) - 0.5 sin^2(beta) = 1.5 cos^2(beta) - 0.5,
    so cos(beta) = sqrt((cos(HNH) + 0.5) / 1.5). Derived here rather than
    hard-coded so the stated bond angle is what actually governs the output.
    """
    cos_beta = math.sqrt((math.cos(math.radians(angle_deg)) + 0.5) / 1.5)
    sin_beta = math.sqrt(1.0 - cos_beta**2)
    atoms = [[0.0, 0.0, 0.0]]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        atoms.append(
            [r * sin_beta * math.cos(phi), r * sin_beta * math.sin(phi), r * cos_beta]
        )
    return np.array(atoms)


def _c2h4(r_cc: float = 1.339, r_ch: float = 1.086, hch_deg: float = 117.6) -> np.ndarray:
    """Ethylene, planar D2h. r(C=C) = 1.339 A, r(CH) = 1.086 A, HCH = 117.6 deg.

    The HCH angle is bisected by the C=C axis, so each H-C-C angle is
    (360 - HCH)/2. Atom order: C, C, H, H (on first C), H, H (on second C).
    """
    hcc = math.radians((360.0 - hch_deg) / 2.0)
    half_cc = r_cc / 2.0
    # Measured from each carbon's outward C->C direction, so cos(hcc) < 0 for an
    # H-C-C angle above 90 deg and the displacement already points AWAY from the
    # other carbon. Adding it (rather than subtracting) is what keeps the
    # hydrogens outside the C=C axis -- getting this sign wrong folds them inward
    # to within 0.2 A of each other, which is what test_no_two_atoms_coincide
    # caught in the first version of this builder.
    dx, dy = r_ch * math.cos(hcc), r_ch * math.sin(hcc)
    return np.array(
        [
            [-half_cc, 0.0, 0.0],
            [half_cc, 0.0, 0.0],
            [-half_cc + dx, dy, 0.0],
            [-half_cc + dx, -dy, 0.0],
            [half_cc - dx, dy, 0.0],
            [half_cc - dx, -dy, 0.0],
        ]
    )


def _benzene(r_cc: float = 1.397, r_ch: float = 1.084) -> np.ndarray:
    """Benzene, D6h. r(CC) = 1.397 A, r(CH) = 1.084 A (standard experimental values).

    For a regular hexagon the circumradius equals the side length, so the carbons
    sit at radius r_cc and the hydrogens radially outward at r_cc + r_ch.
    Atom order: six C, then the six H in the same angular order.
    """
    angles = [math.radians(60.0 * k) for k in range(6)]
    carbons = [[r_cc * math.cos(a), r_cc * math.sin(a), 0.0] for a in angles]
    r_h = r_cc + r_ch
    hydrogens = [[r_h * math.cos(a), r_h * math.sin(a), 0.0] for a in angles]
    return np.array(carbons + hydrogens)


def _ch2s(r_cs: float = 1.611, r_ch: float = 1.093, hch_deg: float = 116.9) -> np.ndarray:
    """Thioformaldehyde, planar C2v. r(C=S) = 1.611 A, r(CH) = 1.093 A, HCH = 116.9 deg.

    Microwave values (Johnson, Powell & Kirchhoff, J. Mol. Spectrosc. 1971) --
    cited as where to check, not as verified here. Atom order: C, S, H, H.
    """
    hcs = math.radians((360.0 - hch_deg) / 2.0)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [r_cs, 0.0, 0.0],
            [r_ch * math.cos(hcs), r_ch * math.sin(hcs), 0.0],
            [r_ch * math.cos(hcs), -r_ch * math.sin(hcs), 0.0],
        ]
    )


def _o2(bond: float = 1.208) -> np.ndarray:
    """O2. r(OO) = 1.208 A (equilibrium bond length, standard reference value).

    Present only as the open-shell validation case: O2's ground state is a triplet
    (3-Sigma-g-), so it exercises the openfermion path that every Tier B molecule
    needs, while its geometry is a single well-known number rather than metal-ligand
    coordinates this repo deliberately does not hold. It is NOT a benchmark target.
    """
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]])


def _fe2s2(r_fe_fe: float = 2.70, r_fe_s: float = 2.20) -> np.ndarray:
    """Idealised planar D2h [Fe2S2] rhombic core. Atom order: Fe, Fe, S, S.

    The 2Fe-2S cluster core found in ferredoxins: two iron centres bridged by two
    sulfides in a planar rhombus. Built from two stated parameters, both typical of
    the oxidised core rather than taken from one crystal structure:

        r(Fe-Fe) = 2.70 A      r(Fe-S) = 2.20 A      -> r(S-S) = 3.47 A

    The irons sit on the x axis at +/- r_fe_fe/2 and the sulfides on the y axis, so
    D2h is exact by construction -- which matters more for term counting than
    geometric accuracy does (see GeometryProvenance.IDEALIZED_MODEL).

    This is a MODEL of the bare core. A real ferredoxin site carries four cysteine
    thiolates, [Fe2S2(SR)4]2-; those ligands are omitted, which changes the
    electronic structure and is the main reason energies from this geometry should
    not be compared with literature values for the protein site.
    """
    half = r_fe_fe / 2.0
    y = float(np.sqrt(r_fe_s**2 - half**2))
    return np.array(
        [[-half, 0.0, 0.0], [half, 0.0, 0.0], [0.0, -y, 0.0], [0.0, y, 0.0]]
    )


def _fe4s4(r_fe_fe: float = 2.73, r_fe_s: float = 2.29) -> np.ndarray:
    """Idealised [Fe4S4] cubane core, exact Td. Atom order: 4x Fe, then 4x S.

    The 4Fe-4S cluster core of ferredoxins and the nitrogenase P-cluster: two
    interpenetrating tetrahedra, Fe4 and S4, which together make a distorted cube
    with Fe and S alternating at its corners. Built from two stated parameters,
    both typical of the oxidised core rather than taken from one crystal structure:

        r(Fe-Fe) = 2.73 A      r(Fe-S) = 2.29 A      -> r(S-S) = 3.62 A

    Each tetrahedron is placed on alternate corners of a cube, so the two scales
    follow from the two distances. With the Fe tetrahedron at +/-(1,1,1)*a and the
    S tetrahedron at the complementary corners *b, the Fe-Fe distance is 2*sqrt(2)*a
    and the three short Fe-S contacts satisfy 3a^2 - 2ab + 3b^2 = r(Fe-S)^2, which
    is the quadratic solved below. Td is therefore exact by construction, and PySCF
    uses its largest abelian subgroup, D2.

    This is a MODEL of the bare core, like ``_fe2s2``: the four cysteine thiolates
    of the protein site are omitted, so energies from it are not comparable with
    literature values for the cluster. Resource counts, which is what this track
    measures, are well defined regardless.
    """
    a = r_fe_fe / (2.0 * math.sqrt(2.0))
    discriminant = 3.0 * r_fe_s**2 - 8.0 * a**2
    if discriminant <= 0:
        raise ValueError(
            f"r(Fe-S)={r_fe_s} is too short for r(Fe-Fe)={r_fe_fe}: no cube places the "
            f"sulfur tetrahedron at that distance"
        )
    b = (a + math.sqrt(discriminant)) / 3.0
    iron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) * a
    sulfur = np.array([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float) * b
    return np.vstack([iron, sulfur])


#: Internal coordinates of the idealised porphine macrocycle, in Angstrom and degrees.
#: Values typical of metalloporphyrin structures; stated here so they can be checked
#: and changed, exactly as ``GeometryProvenance.IDEALIZED_MODEL`` requires.
PORPHINE_INTERNALS: dict[str, float] = {
    "r_fe_n": 2.00,     # Fe-N, metalloporphyrin typical
    "r_n_ca": 1.38,     # pyrrole N-C(alpha)
    "r_ca_cb": 1.44,    # C(alpha)-C(beta)
    "r_cb_cb": 1.35,    # C(beta)=C(beta), the pyrrole double bond
    "r_ca_cm": 1.39,    # C(alpha)-C(meso)
    "r_ch": 1.08,       # aromatic C-H
    "angle_ca_n_ca": 105.0,  # pyrrole internal angle at N
}


def _fep(internals: dict[str, float] | None = None) -> np.ndarray:
    """Idealised planar D4h iron porphine, FeC20H12N4. Order: Fe, 20 C, 4 N, 12 H.

    Iron porphine is the unsubstituted parent of heme: an Fe centre held by four
    pyrrole nitrogens in a planar macrocycle. No literature internal coordinates for
    it are held in this repo and RDKit's MMFF94 has no parameters for the metal, so
    the ring is built here instead, from the stated distances in
    ``PORPHINE_INTERNALS``.

    The construction is a small least-squares solve rather than hand-typed Cartesians.
    Under D4h the whole molecule is generated by one quarter: a nitrogen on +x, its
    two C(alpha) and two C(beta), and one meso carbon on the diagonal. Five unknowns
    (the x,y of C(alpha) and C(beta) and the meso radius) are fixed by five stated
    quantities: r(N-Ca), r(Ca-Cb), r(Cb-Cb), r(Ca-Cm) and the C(alpha)-N-C(alpha)
    angle. The hydrogens are then placed along the outward bisector at r(C-H), and
    four C4 rotations generate the ring. Residuals come out at 1e-10 A, so the
    geometry satisfies its stated parameters exactly, and D4h holds by construction
    -- PySCF uses its largest abelian subgroup, D2h.

    This is a MODEL: it is not an experimental or optimised structure, and the
    out-of-plane ruffling seen in real porphyrins is absent by construction. For term
    counting that is a feature rather than a defect -- Tier A established that exact
    symmetry matters far more than geometric accuracy.

    Raises:
        RuntimeError: If the ring closure does not solve to 1e-6 A, which would mean
            the stated internals are geometrically inconsistent.
    """
    from scipy.optimize import least_squares

    p = dict(PORPHINE_INTERNALS) | (internals or {})
    nitrogen = np.array([p["r_fe_n"], 0.0])
    root_two = math.sqrt(2.0)

    def residuals(unknowns: np.ndarray) -> list[float]:
        ca_x, ca_y, cb_x, cb_y, meso_r = unknowns
        c_alpha = np.array([ca_x, ca_y])
        c_alpha_mirror = np.array([ca_x, -ca_y])
        c_beta = np.array([cb_x, cb_y])
        c_meso = np.array([meso_r / root_two, meso_r / root_two])
        first, second = c_alpha - nitrogen, c_alpha_mirror - nitrogen
        cosine = float(
            first @ second / (np.linalg.norm(first) * np.linalg.norm(second))
        )
        return [
            float(np.linalg.norm(c_alpha - nitrogen)) - p["r_n_ca"],
            float(np.linalg.norm(c_beta - c_alpha)) - p["r_ca_cb"],
            2.0 * cb_y - p["r_cb_cb"],
            float(np.linalg.norm(c_meso - c_alpha)) - p["r_ca_cm"],
            math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) - p["angle_ca_n_ca"],
        ]

    solution = least_squares(
        residuals, x0=np.array([2.9, 1.1, 4.2, 0.7, 3.4]), xtol=1e-14, ftol=1e-14
    )
    if float(np.abs(solution.fun).max()) > 1e-6:
        raise RuntimeError(
            f"the porphine ring closure did not solve: largest residual "
            f"{float(np.abs(solution.fun).max()):.2e}. The stated internals in "
            f"PORPHINE_INTERNALS are geometrically inconsistent."
        )
    ca_x, ca_y, cb_x, cb_y, meso_r = solution.x

    c_alpha = np.array([[ca_x, ca_y], [ca_x, -ca_y]])
    c_beta = np.array([[cb_x, cb_y], [cb_x, -cb_y]])
    ring_centre = np.vstack([nitrogen, c_alpha, c_beta]).mean(axis=0)
    h_beta = np.array(
        [c + p["r_ch"] * (c - ring_centre) / np.linalg.norm(c - ring_centre)
         for c in c_beta]
    )
    c_meso = np.array([meso_r / root_two, meso_r / root_two])
    h_meso = c_meso * (meso_r + p["r_ch"]) / meso_r

    def turn(point: np.ndarray, quarter: int) -> np.ndarray:
        angle = quarter * math.pi / 2.0
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        return rotation @ point

    carbons, nitrogens, hydrogens = [], [], []
    for quarter in range(4):
        nitrogens.append(turn(nitrogen, quarter))
        carbons += [turn(c, quarter) for c in (*c_alpha, *c_beta, c_meso)]
        hydrogens += [turn(h, quarter) for h in (*h_beta, h_meso)]

    planar = np.vstack([np.zeros((1, 2)), *carbons, *nitrogens, *hydrogens])
    return np.hstack([planar, np.zeros((planar.shape[0], 1))])


def _cr2(bond: float = 1.6788) -> np.ndarray:
    """Cr2. r(CrCr) = 1.6788 A, the experimental equilibrium bond length.

    The chromium dimer's formal sextuple bond makes it the standard hard case for
    single-reference methods: its ground state is a singlet that no single determinant
    describes well. That is exactly why it is in Tier C, and why only its RESOURCE
    counts are reported here -- the RHF reference this track builds on is known to be
    a poor description of the state, and its energy is not quoted as a result.
    """
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]])


def _mnc(bond: float = 1.42) -> np.ndarray:
    """MnC. r(MnC) = 1.42 A, optimised in this repo at ROHF/STO-3G, NOT experimental.

    Unlike every other geometry here, this bond length was not taken from a stated
    literature value: none is held in this repo, and MnC is too exotic for RDKit. It
    comes from a scan of the ROHF/STO-3G energy over multiplicity and bond length,
    which also chose the spin state:

        multiplicity 2 (doublet)   -1174.6685 Ha   +40.3 kcal/mol
        multiplicity 4 (quartet)   -1174.7387 Ha    lowest, at r = 1.42 A
        multiplicity 6 (sextet)    -1174.6657 Ha   +42.0 kcal/mol
        multiplicity 8             no converged point on the grid

    Both numbers are therefore reproducible from this repo and METHOD-DEPENDENT, not
    measurements -- a single determinant is a poor description of MnC, which is why it
    sits in Tier C, and the published assignment of its ground state is not settled by
    a calculation at this level. Many points on the scan did not converge at all (7 of
    21 in the fine window), so the minimum is located to about 0.01 A, not better.
    Energies from this geometry are not comparable with literature values; resource
    counts, which depend on the geometry only weakly, are what this track reports.
    """
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]])


#: name -> (builder, atom symbol order the builder emits).
#: The symbol order is part of the geometry: PennyLane pairs symbols[i] with
#: geometry[i], so a mismatch here silently builds a different molecule.
LITERATURE_GEOMETRIES: dict[str, tuple] = {
    "H2": (_h2, ["H", "H"]),
    "H2O": (_h2o, ["O", "H", "H"]),
    "NH3": (_nh3, ["N", "H", "H", "H"]),
    "C2H4": (_c2h4, ["C", "C", "H", "H", "H", "H"]),
    "C6H6": (_benzene, ["C"] * 6 + ["H"] * 6),
    "CH2S": (_ch2s, ["C", "S", "H", "H"]),
    "O2_triplet": (_o2, ["O", "O"]),
    "Fe2S2": (_fe2s2, ["Fe", "Fe", "S", "S"]),
    "Fe4S4": (_fe4s4, ["Fe"] * 4 + ["S"] * 4),
    "FeP": (_fep, ["Fe"] + ["C"] * 20 + ["N"] * 4 + ["H"] * 12),
    "Cr2": (_cr2, ["Cr", "Cr"]),
    "MnC": (_mnc, ["Mn", "C"]),
}

#: Fixed seed for every RDKit embedding, so geometries are reproducible run to run.
RDKIT_EMBED_SEED = 0xC0FFEE


def rdkit_geometry(smiles: str, seed: int = RDKIT_EMBED_SEED) -> tuple[list[str], np.ndarray]:
    """ETKDG embed + MMFF94 optimise a SMILES, returning (symbols, coords in Angstrom).

    Deferred import: RDKit is a core dependency of this repo, but keeping the
    import inside the function means the registry can be inspected (and tested)
    without it, which matters for the molecules that never need embedding.

    Raises:
        RuntimeError: Embedding failed, or MMFF has no parameters for the molecule
            (both are real possibilities for metal-containing species in later
            tiers, and both are better surfaced than silently returning a bad
            geometry).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # RDKit ships only partial type information and the AllChem names below are
    # resolved dynamically, so they are reached through an Any-typed alias. This
    # keeps the module clean under mypy whether or not RDKit's stubs are present,
    # which a `type: ignore` would not (it becomes an unused ignore when they are
    # absent and `warn_unused_ignores` is on).
    allchem: Any = AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise RuntimeError(f"RDKit could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    params = allchem.ETKDGv3()
    params.randomSeed = seed
    if allchem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit ETKDG embedding failed for {smiles!r}")
    if allchem.MMFFHasAllMoleculeParams(mol):
        allchem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        raise RuntimeError(
            f"MMFF94 has no parameters for {smiles!r}; a force-field geometry is not "
            "available, so supply a literature or externally optimised geometry instead"
        )
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(mol.GetNumAtoms())]
    )
    return symbols, coords


def bond_length(coords: np.ndarray, i: int, j: int) -> float:
    """Distance between two atoms, in whatever unit ``coords`` is in."""
    return float(np.linalg.norm(np.asarray(coords)[i] - np.asarray(coords)[j]))


def bond_angle_deg(coords: np.ndarray, i: int, j: int, k: int) -> float:
    """Angle i-j-k in degrees, with j the vertex."""
    c = np.asarray(coords, dtype=float)
    v1, v2 = c[i] - c[j], c[k] - c[j]
    cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


# --------------------------------------------------------------------------------------
# External geometries (Tier B/C). Required because metal geometries cannot be derived
# here -- see GeometryProvenance.EXTERNAL_XYZ.
# --------------------------------------------------------------------------------------


def read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read a standard XYZ file, returning (symbols, coords in ANGSTROM).

    XYZ format: an atom count, a free-text comment line, then one
    ``<symbol> <x> <y> <z>`` per atom. Coordinates are Angstrom by convention, which
    is what this returns; the caller converts with ``to_bohr``.

    Validation is strict on purpose. A geometry is the one Tier B input that cannot
    be checked by inspection, so every way the file can be wrong is reported with
    the line at fault rather than producing a molecule that is quietly not the one
    intended.

    Raises:
        GeometryFileError: Missing file, malformed header, atom count disagreeing
            with the number of coordinate lines, unparseable coordinates, or two
            atoms closer than 0.3 A (which makes HF diverge inscrutably).
    """
    path = Path(path)
    if not path.is_file():
        raise GeometryFileError(f"no such geometry file: {path}")

    lines = [ln.strip() for ln in path.read_text().splitlines()]
    if len(lines) < 3:
        raise GeometryFileError(
            f"{path}: an XYZ file needs an atom count, a comment line and at least "
            f"one atom; found {len(lines)} line(s)"
        )
    try:
        declared = int(lines[0].split()[0])
    except (ValueError, IndexError) as exc:
        raise GeometryFileError(
            f"{path}: first line must be the atom count, got {lines[0]!r}"
        ) from exc

    symbols: list[str] = []
    coords: list[list[float]] = []
    for lineno, line in enumerate(lines[2:], start=3):
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            raise GeometryFileError(
                f"{path}:{lineno}: expected '<symbol> <x> <y> <z>', got {line!r}"
            )
        try:
            xyz = [float(v) for v in parts[1:4]]
        except ValueError as exc:
            raise GeometryFileError(
                f"{path}:{lineno}: could not parse coordinates from {line!r}"
            ) from exc
        symbols.append(parts[0].capitalize())
        coords.append(xyz)

    if len(symbols) != declared:
        raise GeometryFileError(
            f"{path}: header declares {declared} atoms but {len(symbols)} coordinate "
            f"lines were found"
        )

    array = np.array(coords, dtype=float)
    for i in range(len(array)):
        for j in range(i + 1, len(array)):
            separation = float(np.linalg.norm(array[i] - array[j]))
            if separation < 0.3:
                raise GeometryFileError(
                    f"{path}: atoms {i + 1} ({symbols[i]}) and {j + 1} ({symbols[j]}) "
                    f"are {separation:.3f} A apart, which is not a physical structure"
                )
    return symbols, array


# --------------------------------------------------------------------------------------
# Symmetrisation
# --------------------------------------------------------------------------------------


class SymmetrizationError(ValueError):
    """Symmetrising this geometry would have moved atoms materially, so it was refused."""


#: Largest RMSD (Angstrom) a symmetrisation may introduce before it is refused.
#: Imposing a symmetry the molecule genuinely has should be nearly a no-op: pyrazine's
#: MMFF94 structure is already D2h to 1e-4 A. A large RMSD means the assumptions below
#: do not hold for this molecule -- it is not planar, or its elements do not each form
#: a single symmetry orbit -- and the result would be a clean Hamiltonian for the WRONG
#: molecule, which is worse than a noisy one for the right molecule.
MAX_SYMMETRIZATION_RMSD = 0.01


def symmetrize_planar_d2h(symbols: list[str], coords: np.ndarray) -> np.ndarray:
    """Impose exact D2h symmetry on a near-D2h planar geometry. Returns Angstrom.

    WHY THIS EXISTS, measured. Pyrazine's MMFF94 geometry is D2h to within 1e-4 A,
    which looks harmless and is not: integrals that exact symmetry forces to zero come
    out around 1e-10 instead and are kept as Hamiltonian terms. At CAS(6,7)/STO-3G that
    inflated the term count from **462 to 2462** -- a factor of 5.3 from a one-ten-
    thousandth-of-an-Angstrom asymmetry. After symmetrisation the spectrum is perfectly
    clean: 462 terms, none below 1e-6, matching C2H4's behaviour exactly.

    So the Hamiltonian term count is extraordinarily sensitive to exact symmetry, far
    more than to geometric accuracy. That is worth knowing before trusting any term
    count computed on an approximate structure.

    ASSUMPTIONS, which are checked rather than trusted:
      * the molecule is planar;
      * each element forms a SINGLE D2h orbit -- true for pyrazine (2 N, 4 C, 4 H) but
        not for molecules where one element sits at inequivalent sites;
      * there are exactly two atoms of some element on the principal axis, used to
        orient it (nitrogen for pyrazine).

    The procedure: centre; rotate the best-fit plane onto xy and flatten; rotate the
    N...N axis onto x; then within each element replace |x| and |y| by their means over
    that element's atoms, keeping each atom's signs. Only the molecule's own distances
    are used -- nothing is taken from literature.

    Raises:
        SymmetrizationError: If the result differs from the input by more than
            ``MAX_SYMMETRIZATION_RMSD`` after optimal superposition, or if no element
            provides a usable principal axis.
    """
    original = np.asarray(coords, dtype=float)
    if original.shape[0] != len(symbols):
        raise SymmetrizationError(
            f"{len(symbols)} symbols but {original.shape[0]} coordinate rows"
        )

    centred = original - original.mean(axis=0)

    # Best-fit plane onto xy, then flatten. The smallest-variance principal axis
    # becomes z, so a planar molecule loses only its numerical thickness here.
    _, _, vt = np.linalg.svd(centred)
    rotated = centred @ vt.T
    rotated[:, 2] = 0.0

    # Orient a two-atom element along x. Pyrazine's nitrogens define the principal
    # axis; any element with exactly two atoms serves, since in D2h such a pair must
    # lie on an axis.
    axis_element = next(
        (el for el in dict.fromkeys(symbols) if symbols.count(el) == 2), None
    )
    if axis_element is None:
        raise SymmetrizationError(
            "no element has exactly two atoms, so the principal axis cannot be "
            "identified; this routine handles molecules shaped like pyrazine only"
        )
    first, second = (i for i, s in enumerate(symbols) if s == axis_element)
    axis = rotated[first] - rotated[second]
    angle = float(np.arctan2(axis[1], axis[0]))
    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    spin = np.array([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]])
    aligned = rotated @ spin.T

    # Average |x| and |y| within each element, preserving signs. An atom already on an
    # axis (coordinate ~0) is pinned to exactly 0 rather than averaged onto the axis.
    result = aligned.copy()
    for element in dict.fromkeys(symbols):
        rows = [i for i, s in enumerate(symbols) if s == element]
        mean_x = float(np.mean(np.abs(aligned[rows, 0])))
        mean_y = float(np.mean(np.abs(aligned[rows, 1])))
        for row in rows:
            for column, mean in ((0, mean_x), (1, mean_y)):
                value = aligned[row, column]
                result[row, column] = 0.0 if abs(value) < 1e-6 else np.sign(value) * mean

    rmsd = _superposition_rmsd(centred, result)
    if rmsd > MAX_SYMMETRIZATION_RMSD:
        raise SymmetrizationError(
            f"symmetrising moved atoms by {rmsd:.4f} A RMSD, over the "
            f"{MAX_SYMMETRIZATION_RMSD} A limit. This molecule does not satisfy the "
            f"routine's assumptions (planar, one D2h orbit per element), and the result "
            f"would be a clean Hamiltonian for a distorted structure."
        )
    return result


def _superposition_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD between two centred geometries after optimal rotation (Kabsch).

    Rotation-invariant, which matters because symmetrisation reorients the molecule:
    comparing coordinates directly would report a large displacement for a geometry
    that is in fact unchanged.
    """
    u, _, vt = np.linalg.svd(a.T @ b)
    reflection = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    return float(np.sqrt((((a @ (u @ reflection @ vt)) - b) ** 2).sum(axis=1).mean()))
