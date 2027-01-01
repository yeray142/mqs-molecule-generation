# mqs-molecule-generation

A reproduction of [arXiv:2603.22399](https://arxiv.org/abs/2603.22399), "Latent
Style-based Quantum Wasserstein GAN for Drug Design", in PyTorch and PennyLane,
with a second, original track measuring what electronic-structure problems cost
in qubits. Benchmark records are written through
[QPUBench](https://github.com/MQSdk/qpubench).

The paper's pipeline is SMILES → VAE encoder → latent vector → Wasserstein GAN →
VAE decoder → SMILES, where the GAN's generator is a parameterised quantum
circuit. This repository trains that pipeline end to end and scores it on the
paper's own ten-metric significance suite.

## What is here

Two tracks that share nothing but the repository:

| | Generative track | Chemistry track |
|---|---|---|
| Question | Can a quantum generator match a classical one on molecule generation? | What does a molecule's Hamiltonian cost in qubits? |
| Input | MOSES SMILES, 12,000 / 4,087 split | A geometry, charge and spin state |
| Code | `models/`, `training/`, `metrics/`, `circuits/` | `chem/` |
| Docs | [`docs/paper_mapping.md`](docs/paper_mapping.md) | [`docs/benchmark_tiers.md`](docs/benchmark_tiers.md) |

"Qubit budget" means a different thing in each, which is why they are separate:
in the generative track it is the generator's `n_qb`, constrained by
`readout_dim(n_qb, readout) == d_z`; in the chemistry track it is a ceiling on a
Hamiltonian's register size. Two tests enforce that neither imports the other.

## Results

Five seeds per configuration, scored by ⟨Z₀⟩ (paper Eq. 5) against the tuned
classical GAN as reference. Positive means better than classical. These are the
`results/sig_v2` sweep, on the `tuned_lr5e-4_n_ep_1000_seed_0.epoch0550` VAE —
reproduce them with `scripts/check_table4.py --output-dir results/sig_v2`, which
is also what the written report quotes.

| Configuration | Ansatz | n_qb | n_l | Params | ⟨Z₀⟩ here | Paper |
|---|---|---|---|---|---|---|
| S-5-2 | simple | 5 | 2 | 20 | −0.25 | −1.00 |
| S-5-4 | simple | 5 | 4 | 40 | −0.42 | −1.01 |
| B-5-2 | BEL | 5 | 2 | 110 | +0.01 | −0.26 |
| B-5-4 | BEL | 5 | 4 | 210 | +0.05 | −0.27 |

The paper's central ordering reproduces. BEL beats the simple ansatz at every
depth, and B-5-2 reaches classical parity on 110 parameters against the
classical generator's 705,162.

The absolute values do not. The clearest divergence is the simple ansatz's
depth dependence: the paper reports it as flat (−1.00 to −1.01), this
reproduction as degrading (−0.25 to −0.42). One hypothesis for that is
testable, and `scripts/check_output_spread.py` tests it. The simple ansatz here
carries one parameterised rotation per qubit per layer, which is what the
paper's own parameter counts force; its Figure 2 draws four. The entangler
count is the same either way, so this circuit is entangler-dominated at every
depth, and a circuit whose entanglement outruns its rotational freedom drives
each qubit toward a maximally mixed state, whose ⟨Z⟩ and ⟨X⟩ are zero. Since
those expectation values are the generator's output, the symptom would be a
shrinking output range as depth grows. BEL should be immune, because its
parameterised CRY ring adds rotational freedom with every layer.

Figure 2 and the paper's parameter table cannot both be right; this
implementation follows the table, because the "far fewer trainable parameters"
claim rests on it.

### What reproduces and what does not

Each gate is a script that prints its own verdict.

| Gate | Script | Status |
|---|---|---|
| Table 14 — Eq. 5 arithmetic | `check_significance.py` | **PASS**, ⟨Z₀⟩ to within 0.06 |
| Tables 4 and 5 — QGAN vs classical GAN | `check_table4.py --output-dir results/sig_v2` | **PASS** on all four five-seed configurations |
| Table 8 — VAE epoch-count convergence | `check_table8.py` | **Not evaluated.** The study needs nominal-scenario runs at 100, 250, 800 and 1000 epochs; only 100 and 250 were made. The script reports the gap rather than a verdict |
| Table 3 — GANs vs the tuned VAE | `check_table3.py` | **MISMATCH**: ⟨Z₀⟩ −0.65 against the paper's +0.86 |
| Table 7 — input distributions | `check_metrics.py` | **MISMATCH** on all six: IntDiv within 5%, but W(SA), W(QED) and W(Weight) off by 86 to 95% |
| Table 3 — train-set Filters = 0.734 | `test_data_prep.py` | **Unreproducible by construction**, carried as an `xfail` |
| §3.3 — inference on real hardware | — | **Not attempted.** Every circuit here is simulated exactly |

Read the "PASS" rows with their tolerance in mind: `check_table4.py` uses an
absolute tolerance of 1.0 on ⟨Z₀⟩, which is the paper's own "comparable
performance" criterion, not a tight numerical match. It is a check on sign and
scale, deliberately, because the reference distribution itself differs from the
paper's — which is what the mismatched rows above are about.

What the investigation found, recorded in full in
[`docs/paper_mapping.md`](docs/paper_mapping.md):

- **Filters = 0.734 cannot reproduce.** MOSES's released dataset was already
  filtered through that exact function when it was built, so the real
  `mol_passes_filters` lands at exactly 1.0000 on it, as it must. `moses_native`
  is pinned anyway: it is the metric MOSES defines and the right one to apply to
  generated samples downstream.
- **Train-set property means diverge** from Table 3 — mean weight 307.2 against
  the paper's 261.5, mean QED 0.805 against 0.596. A fresh 50,000-molecule draw
  from the checksum-verified MOSES `train` split, on a different seed and
  bypassing the frozen subsample entirely, gives 307.2 and 0.806. That rules out
  a sampling bug here and points at an undisclosed selection step in the paper's
  own data preparation. Every W(X) is measured against this distribution, so the
  Table 3 and Table 7 mismatches are consistent with this being the cause — but
  that has not been demonstrated, and the next item argues against it being the
  whole story.
- **Switching `valid_split` to MOSES's `test_scaffolds`** (scaffold-disjoint
  from train, per MOSES's own README) improved W(LogP) from 58% to 15% relative
  error but left W(SA), W(QED) and W(Weight) almost unchanged — the opposite of
  what scaffold sensitivity predicts if that were the whole story. It is still
  the semantically correct choice, and not a full explanation.

The recommended next step is to ask the authors how the dataset was prepared.
Nothing else found here accounts for the gap.

## Install

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/yeray142/mqs-molecule-generation
cd mqs-molecule-generation
uv sync
```

That installs everything the generative track needs, including PyTorch,
PennyLane and RDKit. The chemistry track and the QASM export path are extras:

```sh
uv sync --extra chem       # PySCF, OpenFermion: the chem/ track
uv sync --extra pennylane  # Qiskit: running exported OpenQASM through QPUBench
uv sync --extra hardware   # qiskit-ibm-runtime; nothing here uses it yet
uv sync --all-extras       # what CI's lint and test jobs install
```

`uv.lock` is committed on purpose. Every run records its hash (see
`utils/manifest.py`), so a result can be traced back to the exact dependency
graph that produced it.

## Running the pipeline

Four stages, each a script with its own `--help`. The whole chain takes hours of
GPU time; the paper reports 9 to 53 minutes on an A100 for the VAE alone, and
CPU-only is much slower.

### 1. Freeze the data split

Already done — `data/processed/` holds the frozen 12,000 / 4,087 split and a
manifest recording the source checksum, seed and RDKit version. To rebuild it:

```sh
uv run python scripts/prepare_data.py prepare --config configs/data/moses_subset.yaml
```

### 2. Train the VAE

```sh
uv run python scripts/train_vae.py --scenario tuned --n-epochs 1000 --seed 0
```

The GAN steps want the tuned scenario: Table 3 always references the tuned VAE.
`--scenario` defaults to `nominal` instead, because the paper's Table 8
epoch-count study is explicitly done on that one. The scenario is part of the
run name, so the two do not collide.

Writes a checkpoint, a per-epoch history CSV, the exact tokenizer vocabulary and
intermediate checkpoints to `results/vae_runs/`. The intermediates are not
optional insurance: this training destabilises well after reaching a good point
— smooth convergence for about 90 epochs, then a KL-explosion feedback loop with
no recovery over the following 100. Without them only the final epoch's
possibly-worse state would be recoverable.

### 3. Train a GAN on its latent space

```sh
# Classical baseline (the reference every quantum result is scored against)
uv run python scripts/train_gan.py \
    --vae-checkpoint results/vae_runs/tuned_n_ep_1000_seed_0.pt \
    --gan-scenario tuned --seed 0

# Quantum generator, same loop and same discriminator
uv run python scripts/train_qgan.py \
    --vae-checkpoint results/vae_runs/tuned_n_ep_1000_seed_0.pt \
    --gan-scenario tuned --ansatz bel --n-qubits 5 --n-layers 2 --readout dual --seed 0
```

The run's `D_l` (`n_qb` for single readout, `2 * n_qb` for dual) must equal the
VAE checkpoint's `d_z`. Run each seed 0 to 4.

### 4. Check against the paper

```sh
uv run python scripts/check_table3.py   # GANs vs the tuned VAE
uv run python scripts/check_table4.py   # QGANs vs the tuned classical GAN
```

Each reads the per-seed JSON the training scripts write, aggregates it, and
reports ⟨Z₀⟩ next to the paper's published value with a pass or fail.

Both default to `--output-dir results/significance_runs`, where the training
scripts write. The numbers in the table above come from a separate, later sweep
in `results/sig_v2` on a better VAE checkpoint; pass `--output-dir results/sig_v2`
to reproduce those. A ⟨Z₀⟩ is only comparable within one directory, since each
carries its own classical reference.

## The chemistry track

Resource scaling across the PennyLane "Top 20 molecules for quantum computing"
list, in three tiers: small drug-like organics (Tier A, a 59-cell grid over
basis set and active space), iron-sulfur clusters and iron porphine (Tier B),
and Cr₂ and MnC (Tier C). Two further Tier C members, oxo-Mn(salen) and FeMoco,
are recorded as unreachable with the measured reason for each.

```sh
uv run python scripts/bench_chem.py --tier a --plan-only      # costs nothing
uv run python scripts/bench_chem.py --tier a --basis sto-3g
```

Start with `--plan-only`: it needs no PennyLane and says which cells exist and
which are skipped and why. Before any Tier B or C build, pin the BLAS threads —
open-shell Hartree-Fock is not reproducible otherwise, and Fe2S2's term count
varied by 73% across identical runs. See [`.env.example`](.env.example) and
[`docs/benchmark_tiers.md`](docs/benchmark_tiers.md).

## The command line tool

```sh
uv run mqs-molecule-generation --help
```

Three cheap commands: `manifest` prints a run's provenance (git SHA, lockfile
hash, package versions), and `train --dry-run` and `eval` check that a
configuration builds and that the metric code runs. **None of them trains
anything** — `train` without `--dry-run` fails and says which script to use. The
real loops are the scripts above.

```sh
uv run mqs-molecule-generation manifest
uv run mqs-molecule-generation train --dry-run --chain --seeds 0 --ansatz bel --n-qubits 5 --n-layers 2
```

## Circuit invariants

Derived from the paper's `N_params` table (§2.2.2) and Eq. 4, and pinned against
all eleven of its rows in `tests/test_ansatz.py`:

```
simple: n_angles = n_qb * n_l
bel:    n_angles = n_qb * (5*n_l + 1)    # the +1 is a final RY per qubit
params  = 2 * n_angles                   # a scalar W and b per angle, Eq. 4
D_l     = n_qb (single readout) | 2*n_qb (dual readout)
```

To see a configuration's circuit, its gate counts and the provenance of every
choice in it:

```sh
uv run python scripts/print_circuits.py --ansatz bel --n-qubits 5 --n-layers 2
```

## Layout

```
src/mqs_molecule_generation/
├── chem/          Geometry, basis sets, active spaces, qubit Hamiltonians
├── circuits/      Ansatz layouts, Eq. 4 angle map, readout, QASM export
├── adapters/      QPUBench backend adapter (quantum SDK imports deferred)
├── data/          MOSES download and split, RDKit filters, SMILES tokenizer
├── models/        VAE, classical GAN, quantum generator, checkpoint I/O
├── metrics/       Validity, SA, IntDiv, properties, Wasserstein, Eq. 5
├── training/      VAE and GAN loops, WGAN-GP losses, latent scaling
├── cli/           Click commands
└── utils/         Run manifest, seeding

scripts/           Every entry point: prepare, train, check, visualise
tests/             1,083 tests, plus 19 marked slow or hardware
docs/              Paper mapping and benchmark tiers
configs/           Hydra and data-preparation configs
data/processed/    The frozen split and its manifest (tracked)
results/           Run outputs (gitignored, reproducible from the above)
```

`external/qpubench/` is gitignored. `uv sync` installs QPUBench from its pinned
git revision; clone it there only to read or hack on it.

## Development

```sh
uv run ruff check src/ scripts/ tests/
uv run mypy src/ scripts/
uv run pytest -m "not slow and not hardware" tests/
```

All three are what CI runs, and all three pass: 1,083 tests, no lint findings,
no type errors. Markers: `slow` needs the real MOSES download, `hardware` needs
QPU credentials.

Two conventions worth knowing before changing anything:

- **Quantum SDK imports are deferred** — `pennylane` and `qiskit` are imported
  inside functions, not at module scope, so `chem/` and `metrics/` stay usable
  without them.
- **Fidelity beats tidiness.** Several oddities are preserved on purpose because
  they change actual numbers: `nn.BatchNorm1d(out_feat, 0.8)` in the classical
  generator (0.8 lands on `eps`, not `momentum` — an upstream artifact MOSES
  inherited), the learning-rate scheduler's off-by-one in `vae_trainer.py`,
  Eq. 4's literal `2*pi*tanh(.)` range. Each is commented where it lives, and
  [AGENTS.md](AGENTS.md) lists them. Do not "fix" one without reading the
  comment.

Any change to a QPUBench schema field must bump `SCHEMA_VERSION`; records are
append-only.

## License

MIT. See [LICENSE.md](LICENSE.md).
