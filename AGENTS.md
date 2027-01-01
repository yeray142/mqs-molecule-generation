# AGENTS.md

Guidance for coding agents working in this repository. Read the
[README](README.md) first for what the project is; this file covers only what is
easy to get wrong.

## The two tracks

`chem/` and the generative pipeline (`models/`, `training/`, `metrics/`,
`circuits/`) solve unrelated problems and must not import each other. Two tests
enforce it — `tests/test_chem_resources.py::test_chem_track_does_not_import_the_generative_pipeline`
and its reverse — because a single stray import would quietly undo the
separation. "Qubit budget" means the generator's `n_qb` in one track and a
Hamiltonian register ceiling in the other; basis sets and active spaces have no
meaning outside `chem/`.

## Commands

```sh
uv sync --all-extras
uv run ruff check src/ scripts/ tests/
uv run mypy src/ scripts/
uv run pytest -m "not slow and not hardware" tests/
```

The last three are what CI runs, and all three pass: 1,083 tests, no lint
findings, no type errors. Keep it that way.

Markers: `slow` needs the real MOSES download; `hardware` needs QPU credentials.
CI installs `--all-extras` so the chem tests actually run instead of skipping.

## Fidelity beats tidiness

This is a reproduction. Several things look like bugs and are deliberate,
because changing them changes published numbers. Each is commented where it
lives — read the comment before touching it:

- `nn.BatchNorm1d(out_feat, 0.8)` in `models/classical_gan.py`: 0.8 lands on
  `eps`, not `momentum`, an upstream copy-paste artifact MOSES inherited.
  Preserved exactly, because it weakens the normalization measurably.
- `CosineAnnealingLRWithRestart`'s off-by-one in `training/vae_trainer.py`:
  `LRScheduler.__init__` calls `step()` once, so the first epoch's LR is
  already slightly decayed. Pinned by a test that says so explicitly.
- `GANTrainer` steps its LR schedulers at the start of each epoch. Harmless
  only because the paper's setting is `gamma=1.0`; move them before using any
  other gamma.
- Eq. 4 is implemented literally: `theta = 2*pi*tanh(.)`, range `(-2pi, 2pi)`,
  even though the paper's prose says `[0, 2pi]`. The formula is taken as
  authoritative; `--angle-mode` exposes the alternative.
- `metrics/properties.py` implements `|LogP| < 5` (Table 3's caption), not §2.3's
  "between 0 and 5". The paper contradicts itself; the caption describes what
  was computed.

## Where training actually happens

`training/gan_trainer.py` and `training/vae_trainer.py` are the real loops,
driven by `scripts/train_*.py`. `training/latent_style_gan.py` is **not** a
training loop despite its name — it holds one run's configuration and builds its
circuits, which is what `mqs-molecule-generation train --dry-run` checks. Its
step methods raise and name the script to use. Do not "implement" them; the
training they once stood in for exists.

The CLI is deliberately cheap: `manifest`, plus configuration checks. Nothing in
`cli/` trains.

## Verification standard

Nothing is marked DONE in `docs/paper_mapping.md` on the strength of "the file
exists". The standard, and the reason a finding that cannot be reproduced is
documented rather than retried:

1. Find the specific number, formula or named function in the paper — or, where
   the paper cites MOSES's definitions without restating them, in MOSES's actual
   source, fetched, not recalled.
2. Write a test that reconstructs it. Where the target is a rounded published
   table, state the expected reconstruction error and why.
3. Run it against real project data where real data exists.
4. A target that cannot be reproduced is a documented, non-blocking finding.
   Two are currently carried: Table 3's Filters (`xfail`) and the train-set
   property means. Do not spend time re-attempting either without reading
   `docs/paper_mapping.md` first.

## Conventions

- **Deferred quantum imports.** `pennylane` and `qiskit` are imported inside
  functions, never at module scope, so `chem/` and `metrics/` work without them.
- **Batch metrics return lists, not dicts.** A SMILES-keyed dict silently
  collapses duplicates and corrupts a generated set's distribution.
- **SA score** comes from `RDConfig.RDContribDir/SA_Score/sascorer.py`'s
  module-level `calculateScore`. There is no `SAScore` class.
- **RDKit's stubs are incomplete** — `Crippen.MolLogP`, `Descriptors.MolWt` and
  `RDLogger.DisableLog` need `# type: ignore[attr-defined]`. See
  `metrics/properties.py`'s docstring.
- **`uv.lock` is committed.** `utils/manifest.py` records its hash in every run.
- **No secrets.** `.env.example` holds names only; values are read from the
  environment inside functions.
- **Adapters** return a `QuantumResult` with `status=FAILED` on recoverable
  errors rather than raising.
- Any change to a QPUBench schema field name or type must bump `SCHEMA_VERSION`.
  Records are append-only.

## Adding code

| Adding a | Follow |
|---|---|
| Circuit | `circuits/ansatz.py` — layouts assert their own angle-index invariants |
| Adapter | `adapters/pennylane_latent_style_adapter.py` |
| Metric | `metrics/` — degrade gracefully when RDKit is unavailable |
| Script | Put the usage in the module docstring, as every existing script does |
| Test | `tests/`, with a marker if it is slow or needs hardware |
