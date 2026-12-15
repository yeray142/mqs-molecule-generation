# Phase 2b: Tiered benchmarking across the PennyLane Top-20 list

Source list: **"Top 20 molecules for quantum computing"** — Jahangiri, Guala, Azad,
Arrazola (PennyLane blog, 23 Jan 2024).

Status: **All three tiers implemented and verified.** Tier A is the full 59-cell
grid, gauge-fixed. Tier B is Fe2S2, Fe4S4 and iron porphine. Tier C is Cr2 and MnC;
its other two planned members, oxo-Mn(salen) and FeMoco, are recorded as
unreachable with the measured reason for each (`molecules.TIER_C_UNREACHABLE`).

---

## 1. Why this is a separate track from the GAN pipeline

The phase brief reads as one pipeline, but it specifies two computations that have
nothing in common. Keeping them in one code path would have required giving
"qubit budget" two different meanings in the same program.

| | **Generative track** (Phases 0–2, existing) | **Chemistry track** (Phase 2b, this document) |
|---|---|---|
| Input | MOSES SMILES (12,000 / 4,087 split) | A molecule's geometry, charge, spin state |
| Pipeline | VAE encode → latent (Q)GAN → decode | Geometry → Hartree–Fock → active space → qubit Hamiltonian |
| "Qubit budget" means | the quantum generator's `n_qb`, constrained by `D_l = readout_dim(n_qb, readout) == d_z` | a ceiling on the Hamiltonian's register size |
| Basis set / active space | **no meaning whatsoever** | the knobs that determine the register size |
| Metrics | validity, uniqueness, novelty, SA, IntDiv, Z₀ | qubits, Pauli term count, coefficient 1-norm, build time |
| Code | `models/`, `training/`, `metrics/`, `circuits/` | `chem/` |

Basis sets and active spaces are undefined for a GAN sampling a VAE latent space,
so they live only in `chem/`. The separation is enforced by tests
(`test_chem_resources.py::test_chem_track_does_not_import_the_generative_pipeline`
and its reverse) rather than by convention, because a single stray import would
quietly undo the distinction.

**V/U/N ceilings come from the generative track, not from Tier A.** The brief
assigns Tier A the job of establishing validity/uniqueness/novelty ceilings, and
that job belongs to the generative pipeline run on drug-like *datasets*. Seven
named molecules are not a trainable distribution, and V/U/N is undefined for
FeMoco. What Tier A establishes here is the **resource** baseline: how register
size, Hamiltonian complexity and build cost scale with basis and active space on
molecules whose chemistry is well understood.

---

## 2. The three tiers

### Tier A — small drug-like organics (implemented)

| Rank | Molecule | Electrons | PennyLane dataset? | Geometry |
|---|---|---|---|---|
| 1 | H₂ | 2 | yes | literature |
| 3 | NH₃ | 10 | yes | literature |
| 4 | H₂O | 10 | yes | literature |
| 7 | C₂H₄ | 16 | yes | literature |
| 9 | CH₂S | 24 | **no** | literature |
| 10 | C₆H₆ (benzene) | 42 | **no** | literature |
| 11 | C₄H₄N₂ (pyrazine) | 42 | **no** | RDKit ETKDG + MMFF94 |

All seven are neutral closed-shell singlets, which is what makes Tier A's
automatic active-space policy defensible.

### Tier B — metal centres: specified, sized and built

| Molecule | Formula | Electrons | Mult. | CAS | Qubits | STO-3G | 6-31G | cc-pVDZ |
|---|---|---|---|---|---|---|---|---|
| Fe2S2 | [Fe₂S₂]²⁺ (2Fe-2S ferredoxin core) | 82 | 11 | (10,11) | 22 | 112 spin orb | 168 | **unavailable** |
| Fe4S4 | [Fe₄S₄]²⁺ (4Fe-4S cubane core) | 166 | 19 | (22,21) | 42 | 224 | 336 | **unavailable** |
| FeP | FeC₂₀H₁₂N₄ (iron porphine) | 186 | 3 | (6,5) | 10 | 302 | 538 | **unavailable** |

All three are now **fully specified and built**. `missing_inputs()` returns empty for
each, which is the gate: a Tier B molecule cannot build without a geometry, a
confirmed charge and multiplicity, and an explicit active space. None of the three
was defaulted — a spin state or active space picked by default would still produce
numbers, which is exactly the failure mode the gate exists to prevent.

1. **Geometry** — `IDEALIZED_MODEL` for all three, built in code, not read from a
   file. This repo holds no literature internal coordinates for iron-sulfur clusters
   or metalloporphyrins and MMFF94 has no parameters for them, so `rdkit_geometry`
   raises rather than returning a bad structure. Instead: Fe2S2 is a planar D2h
   rhombus, Fe4S4 an exact Td cubane from r(Fe-Fe) = 2.73 Å and r(Fe-S) = 2.29 Å, and
   FeP a planar D4h ring whose 37 positions are **solved** by least squares against
   five stated internals (`PORPHINE_INTERNALS`) and asserted to 1e-6 rather than
   hand-typed. Tier A established that term counts depend far more on *exact* symmetry
   than on geometric accuracy, which is what makes an idealised symmetric model a
   defensible input for resource counting — and useless as an energy.
   `--geometry-file <file.xyz>` still works for an external structure; the XYZ reader
   validates strictly (atom count, parse errors with line numbers, atoms closer than
   0.3 Å) and checks composition against the registry.
2. **Spin state** — settled by running the candidates, recorded with the evidence in
   each entry's notes. Fe2S2: high-spin S=5 converges at -3284.33 Ha while the
   closed-shell singlet does not converge at all and lands 1.49 Ha higher. Fe4S4: S=9,
   and no candidate converges under DIIS alone (see the SCF note below). FeP: the
   triplet is lowest at -2218.9072 Ha, 38 kcal/mol below the quintet (-2218.8474) and
   72 below the singlet (-2218.7929), measured at ROHF/STO-3G. In every case the true
   ground state is spin-coupled and no single determinant represents it, so **energies
   from these cells are not ground-state energies**; resource counts are.
3. **Active space** — chosen around the Fe 3d manifold and the Fe-S bridging orbitals,
   and used **verbatim**: if a declared space does not fit the budget the cell is
   skipped with the reason, never shrunk to fit, because unlike Tier A's policy it was
   chosen deliberately. `bench_chem.py --tier b --qubit-budget 22` correctly skips
   Fe4S4 with "declared CAS(22,21) needs 42 qubits".

#### Fe4S4's SCF needs two stages

The high-spin cubane reference **does not converge under DIIS**: 300 cycles leave it
oscillating. A second-order solver started from the default guess does converge, but
onto a *different*, higher stationary point — measured at -6568.2772, -6568.3348 and
-6568.2296 Ha depending on the path, against the DIIS-stalled density's -6568.4767.
The cubane's SCF has several solutions 0.1-0.5 Ha apart, so which one the solver
reaches is part of the specification, not an implementation detail.

`_pyscf_symmetry_builder` therefore **chains the two**: DIIS first, and if it has not
converged, restart `.newton()` *from the stalled density*. That lands on the DIIS
solution and converges it, reproducible to 1.09e-11 Ha across repeats. Tier A and
Fe2S2 converge under DIIS and never reach this branch.

#### The open-shell backend gate

Every Tier B and Tier C molecule is open-shell, and **PennyLane's `dhf` and `pyscf`
backends refuse open-shell systems outright**:

```
molecular_hamiltonian(..., mult=3, method="pyscf")
  -> ValueError: Open-shell systems are not supported for the requested backend.
     Use method = 'openfermion' or change the charge or spin multiplicity.
```

`method="openfermion"` does work (needs `openfermion` and `openfermionpyscf`).
Verified end to end on O₂ triplet from an external XYZ at CAS(4,4): **8 qubits, 81
terms**, against 61 for the closed-shell singlet at the same active space — the
open-shell case is denser because fewer integrals are forced to zero.

So **Tier A's results were produced by code paths that cannot build a single Tier B
molecule.** The backend is a variable to control across tiers, not an implementation
detail, and `ResourceReport.method` records it per row. `build_hamiltonian` refuses an
open-shell cell on a closed-shell backend with that route spelled out, rather than
letting PennyLane's message surface unexplained.

openfermion also enforces an active-electron parity rule tied to the spin state
("for multiplicity 2, the number of active electrons should be odd"), which
`ActiveSpace.validate` already implies transitively from its core-parity and
multiplicity-consistency checks.

#### Basis data for the metals — two real PennyLane defects

Measured against PySCF as an independent source:

| Element | basis | PySCF (sph) | PySCF (cart) | PennyLane | verdict |
|---|---|---|---|---|---|
| Fe/Mn/Cr | STO-3G | 18 | **19** | 19 | ✅ Cartesian |
| Fe/Mn/Cr | 6-31G | 27 | **29** | 29 | ✅ Cartesian |
| Fe | cc-pVDZ | 43 | 49 | **39** | ❌ matches neither |
| Mo | STO-3G | 27 | 29 | **19** | ❌ matches neither |

39 = 49 − 10, exactly one Cartesian f shell, so **PennyLane drops cc-pVDZ's f
functions for the first-row transition metals**. And Mo's 19 is precisely Fe's count,
so PennyLane appears to serve the wrong element entirely; it raises `KeyError('42')`
for Mo at 6-31G and cc-pVDZ.

Both are listed in `basis.BASIS_UNTRUSTED` and **refused** by `n_basis_functions`
rather than recorded, because a wrong count silently mis-sizes every cell built from
it while looking like a result. Consequences: **Tier B must use STO-3G or 6-31G**, and
**FeMoco is blocked at the basis-data level** regardless of its size.

### Fe2S2 — resolved and built

The reference-state question is settled **empirically**, not by argument:

| ROHF reference, STO-3G | converged | energy |
|---|---|---|
| high-spin S=5 (mult 11) | **yes** | -3284.33 Ha |
| closed-shell singlet (mult 1) | **no** | -3282.84 Ha (1.49 Ha higher) |

The physically motivated single determinant -- two Fe(III) d5 centres ferromagnetically
aligned -- converges cleanly, while the closed-shell singlet the registry originally
carried as a placeholder does not even solve. So the high-spin determinant is the
reference: it is the standard broken-symmetry starting point, and it is what makes the
cell well defined. The true ground state is the antiferromagnetically coupled S=0
state, which no single determinant represents, so **energies from this cell are not the
ground-state energy**. Resource counts are well defined regardless, which is what this
track measures.

Two corrections to the original entry: the bare oxidised core is formally
**[Fe2S2]2+**, not the 2- of the thiolate-ligated complex, and its geometry is now an
**idealised planar D2h rhombus** built in-code from r(Fe-Fe) = 2.70 A and
r(Fe-S) = 2.20 A. That is a model, not a crystal structure -- but Tier A established
that term counts depend far more on *exact* symmetry than on geometric accuracy, which
makes an idealised symmetric core a defensible input for resource counting.

**The qubit floor is set by the spin state, not by the budget.** The Fe 3d manifold is
10 orbitals holding 10 electrons, but at S=5 all ten are singly occupied, leaving no
virtual orbital and no excitation inside the space -- PennyLane refuses it outright.
The minimum meaningful space is therefore **CAS(10,11) at 22 qubits**, above the
brief's 15-qubit ceiling. The 5/10/15 ladder cannot accommodate Tier B at all.

Built with symmetry-adapted orbitals (`--method pyscf_symmetry`), 22 qubits:

| basis | significant terms | noise | core-free 1-norm |
|---|---|---|---|
| STO-3G | 2662 | 20 | 58.04 |
| 6-31G | 2762 | 8 | 29.72 |

For comparison, the densest Tier A cell is NH3 at 1590 terms on 14 qubits. These are
the gauge-fixed numbers; the 5394/3178 counts this document used to record came from
the thread-pinned OpenFermion path, which is one gauge choice among many (below).

#### All of Tier B and C as built

`pyscf_symmetry`, Jordan-Wigner, significant terms are |c| > 1e-6, 1-norm is core-free:

| Molecule | Basis | Mult. | CAS | Qubits | Terms | Noise | 1-norm (Ha) | Build |
|---|---|---|---|---|---|---|---|---|
| Fe2S2 | STO-3G | 11 | (10,11) | 22 | 2662 | 20 | 58.04 | 2.6 s |
| Fe2S2 | 6-31G | 11 | (10,11) | 22 | 2762 | 8 | 29.72 | 4.6 s |
| Fe4S4 | STO-3G | 19 | (22,21) | 42 | 65976 | 4804 | 354.68 | 62.3 s |
| Fe4S4 | 6-31G | 19 | (22,21) | 42 | 67424 | 3580 | 292.61 | 215.2 s |
| FeP | STO-3G | 3 | (6,5) | 10 | 224 | 8 | 13.17 | 14.2 s |
| FeP | 6-31G | 3 | (6,5) | 10 | **132** | 0 | 4.25 | 172.1 s |
| Cr2 | STO-3G | 1 | (12,12) | 24 | 3725 | 24 | 45.54 | 2.3 s |
| Cr2 | 6-31G | 1 | (12,12) | 24 | 3657 | 52 | 32.23 | 2.5 s |
| MnC | STO-3G | 4 | (11,11) | 22 | 5466 | 16 | 49.25 | 14.8 s |
| MnC | 6-31G | 4 | (11,11) | 22 | 6234 | 26 | 45.85 | 4.8 s |

**The headline of the whole chemistry track is in that table.** Iron porphine is the
largest molecule in the study, 37 atoms and 186 electrons, and in 6-31G it is the
*cheapest*: 132 significant terms, identical to ethylene's count at 10 qubits and
under a third of benzene's 426 at 14. MnC is a diatomic and gives 6234 at 22 qubits,
more than the four-atom Fe2S2 core on the identical register. Register size and what
is correlated inside the active space decide the cost; the molecule hanging off them
barely registers.

Two notes on reading it. First, these were built multithreaded, and Fe2S2's cells
reproduce the thread-pinned values **to every digit** (2662/2762, 58.04/29.72) — on
the one cell where unpinned runs used to scatter by 73%. Symmetry adaptation, not
thread pinning, is what fixes the gauge, and it is the only control the built results
rely on. Second, 6-31G having *fewer* terms than STO-3G for FeP and Cr2 is not an
error: a larger basis changes which orbitals the active space selects, and here it
selects a cleaner, more symmetric set.

### The orbital gauge problem -- the most important Tier B caveat

**For a system with a degenerate open-shell manifold, the Pauli term count is not a
well-defined property of the molecule.** Measured on the *same* Fe2S2 cell, repeatedly:

| | raw terms | significant |
|---|---|---|
| multithreaded (default) | 7932 / 18260 / 16024 / 17492 | 5806 / 13770 / 11710 / 14026 |
| single-threaded | 6422, every run | 5394, every run |

A **73% spread -- a factor of 2.4** -- for an identical input. Threaded LAPACK returns
different, equally valid eigenvectors within the 10-orbital 3d manifold on different
runs; different active orbitals give different integral sparsity.

Two consequences, the second being the one that matters:

1. **Pin the BLAS threads** for any open-shell run:
   `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. `bench_chem.py` warns
   when they are unpinned and a molecule is open-shell.
2. That makes the answer **reproducible but not canonical.** The single-threaded 5394
   lies *below* the entire multithreaded spread, so it is one gauge choice among many.
   A different orbital basis within the degenerate manifold is equally physical and
   gives a different count.

So a term count from the plain path must carry its thread setting and be understood as
gauge-dependent. **Planning hardware from a single such number can be wrong by 2.4x.**
This is now fixed rather than merely documented: every built cell in this document uses
symmetry-adapted orbitals (next section), which removes the freedom at its source, and
thread pinning is no longer needed. Verified in the pipeline: a multithreaded rebuild
of both Fe2S2 cells returns 2662 and 2762 significant terms and one-norms of 58.04 and
29.72 Ha, identical to the pinned run, on the very cell where unpinned runs once
scattered by 73%.

This is Tier A's residual noise floor, hugely amplified: those molecules have 2-3
degenerate frontier pairs and varied ~2%; Fe2S2's manifold is ten near-degenerate
orbitals and varies 73%.

### The fix: symmetry-adapted orbitals (`--method pyscf_symmetry`)

The gauge freedom is removable. Requesting symmetry-adapted orbitals from PySCF
(`symmetry=True`) fixes the orbital basis within each degenerate irrep. Measured on
Fe2S2's active-space ERIs, three runs each:

| | nonzero active ERIs | spread |
|---|---|---|
| STO-3G plain | 3241 / 3229 / 3221 | 0.6% |
| STO-3G **sym-adapted** | 1861 / 1861 / 1861 | **0.0%** |
| 6-31G plain | 2309 / 2845 / 2541 | 20.9% |
| 6-31G **sym-adapted** | 1929 / 1929 / 1929 | **0.0%** |

It also makes the Hamiltonian genuinely **sparser** (3241 -> 1861): the extra nonzeros
in the plain case were symmetry-breaking artifacts, the same mechanism that inflated
pyrazine's count.

`openfermionpyscf` cannot pass `symmetry=True`, so this is a separate backend that
goes to PySCF directly (symmetry-adapted ROHF/RHF, `CASCI.get_h1eff/get_h2eff`) and
assembles the qubit operator through `qml.qchem.fermionic_observable` +
`qml.jordan_wigner`. Jordan-Wigner only.

**Two gates guard it, and the second is the one that matters.** Matching a known term
count is NOT sufficient evidence of a correct integral convention: six of the 24 ERI
permutations give H2O CAS(6,5)'s 252 terms, and the first permutation tried gave 252
while being wrong by 3.5e-2 Ha. So the real gate is that the qubit Hamiltonian's
spectrum must contain PySCF's CASCI ground-state energy, which it does to **1e-13 Ha**.

Fe2S2 built this way, threads unpinned:

| basis | significant terms | core-free 1-norm | reproducible |
|---|---|---|---|
| STO-3G | 2662 | 58.04 | exactly, run to run |
| 6-31G | 2762 | 29.72 | exactly, run to run |

Against the openfermion range of 5806-14026 for the same cell. Only the RAW count
still moves by ~8 terms of numerical noise, which is what the cutoff is for -- so
report `n_terms_significant`, as everywhere else in this track.

**This supersedes the thread-pinning advice above** for open-shell work. Pinning gives
within-machine reproducibility only; symmetry adaptation fixes the gauge itself, and
two different machines agree.

### Tier C -- strongly correlated: two of four built

Planned membership: MnC, Cr₂, oxo-Mn(salen), FeMoco (stretch). **Cr₂ and MnC are
built**; the other two are recorded in `molecules.TIER_C_UNREACHABLE` rather than
dropped, so "Tier C is complete" reads as the claim about two molecules that it is.

What makes these Tier C is correlation, not size. Cr₂'s formal sextuple bond and MnC's
open-shell metal-carbon multiple bond are both poorly described by a single
determinant, so **their energies are not reported as results** -- only their resource
counts, which is what this track measures. Both are diatomics, which reduces the one
input this track cannot derive to a single number: Cr₂ uses its experimental
r = 1.6788 Å, while MnC's bond length and spin state were both determined here by a
ROHF/STO-3G scan over multiplicity and bond length, making them reproducible from this
repo and method-dependent rather than measurements.

**oxo-Mn(salen)** is not blocked by code: it needs an external optimised geometry,
because its salen ligand has no symmetry to idealise towards the way the Fe2S2 rhombus
and Fe4S4 cube do. Supply `--geometry-file` and a confirmed spin state and it builds.

**FeMoco** is blocked twice. PennyLane's Mo basis data is wrong in every basis set here
(STO-3G returns Fe's count; 6-31G and cc-pVDZ raise `KeyError('42')`), so no Mo cell
can be *sized* -- the symmetry-adapted backend reads its basis from PySCF and would
build one, but the planning path that decides what fits would be running on fabricated
numbers. And the MoFe7S9C cluster with its homocitrate is a ~100-qubit active space,
an open research problem rather than a cell to fill in. It stays a stretch target.

No PennyLane dataset exists for any molecule past rank 8, and every heavier element
needs `load_data=True` (network plus `basis-set-exchange`).

---

## 3. The three sweep axes, and how two of them are coupled

The brief asks for three axes varied "orthogonally". Two of them are the same dial.

### Finding 1 — the qubit budgets 5/10/15 are not reachable as exact targets

Under Jordan–Wigner (and parity, and Bravyi–Kitaev), the register size is a fixed
function of the active space:

```
n_qubits = 2 × n_active_orbitals      →  always EVEN
```

So 5 and 15 qubits cannot occur at all, and 10 occurs only as a 5-orbital space.
The brief's 5/10/15 are the *source paper's generator widths* (`n_qb`), where any
integer is fine; as Hamiltonian registers they have to be read as **ceilings**:

| Budget | Active orbitals | Realised qubits |
|---|---|---|
| ≤ 5 | 2 | **4** |
| ≤ 10 | 5 | **10** |
| ≤ 15 | 7 | **14** |

Every `SweepCell` and every `ResourceReport` carries **both** `qubit_budget` and
the realised `n_qubits`, so no results table can imply a 15-qubit run that was
really 14. Pinned by `test_the_briefs_budgets_realise_as`.

### Finding 2 — "qubit budget" and "active-space size" are the same axis

Since qubits are `2 × n_active_orbitals`, a fully crossed grid over both does not
exist. What the code does instead:

- **`basis`** — genuinely orthogonal. It changes the full space (how much
  correlation is available, and the quality of the active orbitals) while leaving
  the active-space size free.
- **`qubit_budget`** — the ceiling.
- **`active_orbitals`** — where *inside* that ceiling the run sits. The default
  fills the budget; `--active-orbitals 2 3 4 5` sweeps below it.

So the budget and active-space axes are **nested, not crossed**. Cells that cannot
exist are returned with a `skip_reason` instead of being dropped, so "no 5-qubit
cell for this request" appears in the output as a stated fact rather than a missing
row.

### Finding 3 — a larger active electron count can allow *more* active orbitals

The frozen core occupies `(n_electrons − active_electrons) / 2` orbitals, and
`core + active ≤ basis orbitals`. So raising the electron count shrinks the core
and frees orbitals. Water/STO-3G (10 electrons, 7 orbitals) admits **CAS(6,5)** —
2 core + 5 active = 7 — and therefore uses the full 10-qubit budget; a naive
"one electron per orbital" choice of 4 electrons needs 3 core + 5 active = 8
orbitals, does not fit, and silently falls back to CAS(4,4) at 8 qubits.

An early version of `electrons_for_orbitals` had exactly that bug. It is now fixed
and pinned by `test_water_sto3g_at_10_qubits_is_cas_6_5`.

### Finding 4 — "fill the budget" produces zero-correlation active spaces

Filling *n* orbitals with 2*n* electrons leaves no virtual orbital, so the active
space contains a single determinant and its energy is just Hartree–Fock. The naive
reading of "use the whole qubit budget" gives water **CAS(10,5)**: a 10-qubit run
with no correlation at all.

The default policy is therefore `BALANCED_FRONTIER` (roughly one electron per
active orbital, straddling the HOMO–LUMO gap). `ActiveSpacePolicy.FILL` is kept
only to document the trap, and `ActiveSpace.is_degenerate` flags the condition
wherever it arises, including in the reports and the sweep summary.

---

## 4. Verified facts, and the provenance of each

Everything in this track that could have been recalled wrongly was measured.
The conventions below are the ones that actually bit during implementation.

### Basis-function counts — measured against PennyLane 0.45.1

`chem/basis.py`'s per-element table was built by constructing probe molecules and
counting `len(Molecule.basis_set)`, not from memory.
`scripts/check_chem_basis.py` re-runs that measurement against whatever PennyLane
is installed and **fails** on a mismatch.

| | H | C | N | O | S |
|---|---|---|---|---|---|
| STO-3G | 1 | 5 | 5 | 5 | 9 |
| 6-31G | 2 | 9 | 9 | 9 | 13 |
| cc-pVDZ | 5 | 15 | 15 | 15 | 19 |

**cc-pVDZ uses Cartesian d shells (6 functions), not spherical (5).** Carbon is 15
functions, not the textbook 14. A table built on the spherical convention
under-predicts every cc-pVDZ register by two qubits per heavy atom. This cost two
wrong predictions while writing the module: benzene/cc-pVDZ is **240** spin
orbitals, not the 228 the spherical count gives.

**Sulfur is absent from PennyLane's bundled basis data** for all three basis sets.
CH₂S requires `load_data=True`, which needs the `basis-set-exchange` package and
network access. `MoleculeSpec.requires_load_data` surfaces this before a sweep
starts rather than failing mid-run; `--skip-load-data` excludes it.

### PennyLane Datasets availability — verified against the source post

Only ranks **1–8** have dataset entries. Nothing from rank 9 onward does, so
**three of Tier A's seven molecules (CH₂S, benzene, pyrazine) must have their
Hamiltonians built from geometry**. Pinned by
`test_dataset_availability_matches_the_source_post`.

### Geometry provenance — per molecule, and not interchangeable

- **`LITERATURE`** — built from experimental bond lengths and angles quoted inline
  in each builder's docstring. Those citations say *where to check*, not that they
  were re-verified against the primary source. Every one is round-tripped by a test
  that measures the bond lengths and angles back out of the Cartesian coordinates;
  this caught a sign error that folded all four ethylene hydrogens inward to within
  0.21 Å of each other.
- **`RDKIT_ETKDG`** — ETKDG embedding plus MMFF94 optimisation at a fixed seed
  (reproducible). **Energies on an MMFF geometry are not comparable to literature
  values.** No Tier A molecule now uses this provenance unmodified.
- **`RDKIT_ETKDG_SYMMETRIZED`** — the above with the molecule's own point-group
  symmetry imposed exactly. Pyrazine only.

#### Exact symmetry matters far more than geometric accuracy

The claim above that "qubit and term counts are unaffected" by an approximate geometry
was **wrong**, and this is the measurement that disproved it.

Pyrazine's MMFF94 structure is D2h to within **10⁻⁴ Å**. That looks harmless. It is not:
integrals that exact symmetry forces to zero come out around 10⁻¹⁰ instead and are kept
as Hamiltonian terms. At CAS(6,7)/STO-3G this inflated the term count **from 462 to
2462 — a factor of 5.3 from a one-ten-thousandth-of-an-Ångström asymmetry.**

`symmetrize_planar_d2h` imposes the symmetry using only the molecule's own distances —
nothing from literature. It is geometrically a no-op: **0.0001 Å RMSD** after optimal
superposition, every bond length preserved to four decimal places. The effect on the
Hamiltonian is total:

| CAS(6,7)/STO-3G | raw terms | ≤ 1e-6 | significant |
|---|---|---|---|
| MMFF94 as embedded | 2462 | 1816 | 646 |
| D2h imposed | **462** | **0** | **462** |

The routine refuses rather than distorting: if symmetrising would move atoms by more
than 0.01 Å RMSD, it raises, since a clean Hamiltonian for the wrong structure is worse
than a noisy one for the right structure.

Corrected pyrazine counts, all with a clean spectrum:

| basis | CAS(2,2) | CAS(4,5) | CAS(6,7) |
|---|---|---|---|
| STO-3G | 15 | 132 | 462 |
| 6-31G | 15 | 156 | 462 |
| cc-pVDZ | 15 | 156 | 454 |

**Those are exactly ethylene's counts** at STO-3G (15 / 132 / 462), despite pyrazine
having 42 electrons and 10 atoms against ethylene's 16 and 6. Both are D2h with
non-degenerate frontier orbitals. Benzene, which has degenerate π orbitals, gives
738–802 at the same active space, and NH₃ with its degenerate frontier set gives 2950 —
the densest in Tier A from the smallest molecule. Five molecules is too few to call this
a law, but it does rule out size and electron count as the driver, and it is what the
earlier NH₃ result already suggested.

Geometry is passed to PennyLane in **Bohr**. Passing Angstrom still "works" and
shrinks every bond by a factor of 1.89, so the conversion is explicit and tested.

### Measured end-to-end results (PennyLane 0.45.1, STO-3G)

| Cell | Qubits | Terms | Build | Active fraction |
|---|---|---|---|---|
| H₂ CAS(2,2) | 4 | 15 | <0.1 s | 100% |
| NH₃ CAS(2,2) | 4 | 27 | 1.5 s | 25% |
| NH₃ CAS(4,5) | 10 | 656 | 2.8 s | 62.5% |
| NH₃ CAS(8,7) | 14 | 2326 | 6.0 s | 87.5% |
| H₂O CAS(2,2) | 4 | 15 | 1.3 s | 28.6% |
| H₂O CAS(6,5) | 10 | 252 | 1.4 s | 71.4% |
| H₂O CAS(10,7) | 14 | 1086 | 2.9 s | 100% |
| C₂H₄ CAS(2,2) | 4 | 15 | 23.2 s | 14.3% |
| C₂H₄ CAS(4,5) | 10 | 132 | 22.0 s | 35.7% |
| C₂H₄ CAS(6,7) | 14 | 462 | 21.7 s | 50% |

H₂/STO-3G comes out at the widely published 4 qubits / 15 Pauli terms.

**Cost is driven by the full basis, not the active space.** C₂H₄'s *4-qubit* cell
takes as long as its 14-qubit cell, because the Hartree–Fock solve runs over the
full space before truncation. A small register does not make a cell cheap.

### The backend choice, and why it is not optional

`--method` selects the electronic-structure backend, and the difference is not a
constant factor:

| Molecule | Basis functions | `dhf` | `pyscf` |
|---|---|---|---|
| H₂O | 7 | 0.8 s | 0.2 s |
| C₂H₄ | 14 | 14 s | 0.1 s |
| CH₂S | 16 | 36 s | 0.2 s |
| C₆H₆ | 36 | **~15 min** | 1.4 s |
| C₄H₄N₂ | 34 | ~12 min | 2.6 s |

`dhf` is PennyLane's own differentiable Hartree–Fock: pure Python, no extra
dependency, and the only option if the Hamiltonian must be differentiated with
respect to geometry. Its cost grows as roughly N⁴ in basis functions, which makes
**benzene and pyrazine effectively unrunnable under it** — three budgets × ~15 min,
per basis. `--method pyscf` does the same cells in seconds. The full 21-cell STO-3G
sweep takes about 12 seconds with `pyscf`.

`bench_chem.py` prints an estimated total before building, and flags any cell over
two minutes, so this is a visible decision rather than something discovered by
watching a run that appears to have stalled.

#### Reported cost columns: use the filtered ones

Two of the three cost numbers are contaminated as raw backend output, so each is
reported both ways and the derived column is the one to use:

- **`n_terms_significant`**, not `n_terms`. Pyrazine at CAS(6,7)/STO-3G reports 2462
  raw terms, of which **1816 have |c| ≤ 1e-6** — numerical noise, against benzene's 8.
  The cause is pyrazine's MMFF94 geometry: integrals that exact D2h symmetry forces to
  zero come out near 1e-10 and get kept. Filtered, it is 646 / 526 / 458, which puts
  it *below* benzene rather than at four times its cost — the raw count inverts the
  ranking. `coefficient_cutoff` records the threshold used.

  **Pyrazine is now fixed at source** (see §4), so the registry no longer produces
  those noise terms. The cutoff remains in place because it is what detected the
  defect, and because benzene still straddles it.

  **The cutoff is a diagnostic, not a correction**, and the measured magnitude
  distribution of the *unsymmetrised* pyrazine at CAS(6,7)/STO-3G shows why — there is
  no gap at 10⁻⁶ to sit in:

  | decade | C2H4 | C6H6 | C4H4N2 |
  |---|---|---|---|
  | (1e-8, 1e-7] | 0 | 0 | 1300 |
  | (1e-7, 1e-6] | 0 | 8 | 516 |
  | (1e-6, 1e-5] | 0 | 40 | 184 |
  | (1e-5, 1e-4] | 0 | 84 | 32 |
  | (1e-4, 1e-3] | 44 | 236 | 60 |

  C₂H₄ has nothing below 1e-4, so its 462 is exactly reproducible. Pyrazine's
  contamination **spanned** the cutoff — a further ~184 terms in (1e-6, 1e-5] were the
  same residue — which is why no threshold fixed it and the geometry had to.

#### A residual noise floor from orbital degeneracy, which geometry cannot fix

After pyrazine was symmetrised, a small amount of sub-cutoff noise remains in exactly
the molecules with **degenerate frontier orbitals**:

| molecule | point group | degenerate frontier pairs | noise terms (STO-3G / 6-31G / cc-pVDZ) |
|---|---|---|---|
| NH₃ | C3v | 2 | 0 / 0 / 48 |
| C₆H₆ | D6h | 3 | 16 / 12 / 8 |
| C₂H₄ | D2h | 0 | 0 / 0 / 0 |
| H₂O | C2v | 0 | 0 / 0 / 0 |
| CH₂S | C2v | 0 | 0 / 0 / 0 |
| C₄H₄N₂ | D2h | 0 | 0 / 0 / 8 |

Within a degenerate subspace the orbitals are determined only up to a unitary rotation,
and the diagonaliser returns an arbitrary member of that family which does not respect
the molecular symmetry exactly. Integrals that symmetry would force to zero therefore
come out small but non-zero.

**This is distinct from the pyrazine defect and is not fixable by a better geometry** —
it is a property of how degenerate orbitals are resolved numerically. Practical
consequence: term counts for NH₃ and benzene are reproducible to roughly ±2% (8–48
terms out of 700–2950), so they should not be quoted to the last digit, while the
non-degenerate molecules' counts are exact and reproducible. None of the phase's
conclusions depend on that margin.
- **`coefficient_one_norm_core_free`**, not `coefficient_one_norm`. The identity term
  carries the frozen-core energy and dominates everything: CH₂S/CAS(2,2) is 432.17
  total of which **431.35 is the identity**, leaving 0.83. Ranking molecules by the
  raw 1-norm ranks them by nuclear charge. Stripped of the core, all Tier A CAS(2,2)
  cells collapse to 0.83–1.89, as they should.

**What is and is not comparable between backends.** Verified on H₂/CAS(2,2),
H₂O/CAS(6,5), H₂O/CAS(10,7) and NH₃/CAS(4,5):

- **Qubit counts and Pauli term counts are identical.** Safe to mix in one table.
  Every cell computed with `dhf` reproduces exactly under `pyscf`.
- **Coefficient 1-norms are not.** They agree to ~1 × 10⁻⁶ for H₂ and H₂O, but
  differ by 0.22 (0.3%) for NH₃. This is *not* an SCF convergence problem — the two
  backends' HF energies agree to 2 × 10⁻⁸. The cause is **active-space orbital
  selection under degeneracy**: NH₃'s HOMO is a degenerate pair, and which member
  lands in a 5-orbital active space is not uniquely determined. Benzene (D6h) has
  the same degeneracy.

`ResourceReport.method` records the backend on every row, so a table cannot
silently mix them. Do not compare 1-norms across backends for any molecule with
degenerate frontier orbitals.

---

## 5. Running it

```sh
# 1. Confirm the basis table still matches the installed PennyLane. Do this after
#    any PennyLane upgrade -- every predicted qubit count depends on it.
uv run python scripts/check_chem_basis.py

# 2. See the grid without building anything (needs no PennyLane).
uv run python scripts/bench_chem.py --tier a --plan-only

# 3. Cheapest real pass: the smallest basis.
uv run python scripts/bench_chem.py --tier a --basis sto-3g \
    --table results/chem_bench/tier_a_sto3g.csv

# 4. The full three-axis sweep. Use pyscf here; benzene/cc-pVDZ (240 spin
#    orbitals) is the expensive corner, and --max-spin-orbitals bounds it.
uv run python scripts/bench_chem.py --tier a \
    --basis sto-3g 6-31g cc-pvdz --qubit-budget 5 10 15 \
    --method pyscf --continue-on-error \
    --table results/chem_bench/tier_a_full.csv

# 5. Sweep the active-space axis inside each budget instead of filling it.
uv run python scripts/bench_chem.py --tier a --molecules C6H6 --basis sto-3g \
    --active-orbitals 2 3 4 5 6 7

# Tests (the real-PennyLane cross-checks are marked slow)
uv run pytest tests/test_chem_*.py -q
uv run pytest tests/test_chem_*.py -q -m "not slow"
```

The default Tier A grid is 7 molecules × 3 bases × 3 budgets = **63 cells, 59 of
them runnable**. The four exceptions are all H₂ in a non-minimal basis, and the
reason is a backend limitation rather than a gap here: `molecular_hamiltonian`
**silently ignores a truncated active space when the frozen core is empty**,
returning the full space instead. Measured on H₂O/6-31G — CAS(10,7) with core=0
gave 26 qubits where 14 was requested, while CAS(8,7) with core=1 gave 14
correctly. H₂'s two electrons leave no core for any active space, so H₂ is
constructible only where its *full* space fits the budget: 4 qubits at STO-3G, 8
at 6-31G (budgets 10 and 15 only), and never at cc-pVDZ, whose 20-qubit full space
exceeds every budget in this phase.

This was originally caught at build time by `build_hamiltonian`'s
qubit-prediction cross-check, which is precisely why that check exists: without
it, four cells would have been recorded at two to five times their requested
register size as though they were the requested runs. The planner now rejects them
up front with the reason stated. Per-cell JSON goes to `results/chem_bench/<cell_id>.json`, following
the project's convention of putting run metadata in the filename.

---

## 6. What is still needed for Tier B

Infrastructure is done: specs, sizing, open-shell backend, strict XYZ loading,
declared-active-space handling, and the input gate. What remains is chemistry.

Fe2S2 is done. Remaining:

1. **Symmetry-adapted or localised active orbitals**, to make the orbital gauge
   explicit. Highest-value item: without it no Tier B term count is reproducible
   across environments, let alone canonical.
2. **Geometries for Fe4S4 and FeP** as XYZ files — a cubane core and a 37-atom
   macrocycle are not idealisable from two parameters the way the Fe2S2 rhombus is.
2. **Charge and spin state per molecule**, confirmed for the experiment rather than
   taken from the shipped placeholders.
3. **An active space per molecule**, chosen around the Fe 3d manifold.
4. **A decision on reference state.** This is the one that may need more than inputs:
   a coupled-spin cluster ground state is not a single determinant, so a
   restricted/ROHF reference may be inadequate no matter which active space is
   chosen. If so, Tier B needs a broken-symmetry or multireference route, which
   would change the boundary in `chem/hamiltonian.py` rather than just its arguments.
5. **Pyrazine's geometry** (Tier A cleanup): replace the MMFF94 structure with a
   literature D2h one, which should remove its ~1800 noise terms at source.

```sh
# runnable TODAY: confirm the open-shell backend works here, before commissioning
# any geometry. If this fails, no Tier B molecule will build whatever inputs you give it.
uv run python scripts/bench_chem.py --validate-open-shell --method openfermion

# once the three inputs exist
uv run python scripts/bench_chem.py --tier b --molecules Fe2S2 \
    --basis sto-3g --qubit-budget 10 15 \
    --geometry-file geometries/fe2s2.xyz \
    --active-space 10 8 --confirm-spin-state \
    --method openfermion --table results/chem_bench/tier_b.csv

# sizing works today, without any of them
uv run python scripts/bench_chem.py --tier b --plan-only
```
