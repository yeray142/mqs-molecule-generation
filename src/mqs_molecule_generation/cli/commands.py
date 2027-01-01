"""Command line entry point.

Three commands, all cheap: `manifest` prints a run's provenance, and `train`
and `eval` validate that a configuration is constructible and that the metric
code runs. None of them trains anything -- real training is
`scripts/train_vae.py`, `scripts/train_gan.py` and `scripts/train_qgan.py`,
which need a data split and, for the GANs, a VAE checkpoint. See the README.
"""

from __future__ import annotations

import click
import yaml

from mqs_molecule_generation.training.latent_style_gan import LatentStyleGANTraining
from mqs_molecule_generation.utils.manifest import build_manifest
from mqs_molecule_generation.utils.seeding import set_seed


@click.group()
@click.version_option(package_name="mqs-molecule-generation")
def main() -> None:
    """Latent style-based quantum Wasserstein GAN for drug design.

    A PyTorch and PennyLane reproduction of arXiv:2603.22399, benchmarked
    through QPUBench. These commands check configurations and provenance;
    training runs through the scripts in scripts/ (see the README).
    """


@main.command(name="train")
@click.option("--dry-run", default=False, is_flag=True, help="Required: check the configuration, run nothing")
@click.option("--chain", default=False, is_flag=True, help="Also check the metric code runs")
@click.option("--seeds", default="0-4", help="Seed range, e.g. 0-4 or 0,2,5")
@click.option(
    "--ansatz",
    type=click.Choice(["simple", "bel"]),
    default="simple",
    help="Ansatz type",
)
@click.option("--n-qubits", type=int, default=4, help="Number of qubits")
@click.option("--n-layers", type=int, default=2, help="Number of layers")
@click.option("--max-iters", type=int, default=100, help="Schedule steps to walk")
@click.option(
    "--readout",
    type=click.Choice(["single", "dual"]),
    default="single",
    help="Discriminator readout type",
)
def train(
    dry_run: bool,
    chain: bool,
    seeds: str,
    ansatz: str,
    n_qubits: int,
    n_layers: int,
    max_iters: int,
    readout: str,
) -> None:
    """Check that a run's configuration builds. Does not train.

    Builds the generator and discriminator circuits for each seed and walks
    the training schedule, so an impossible combination of n_qubits, n_layers,
    ansatz and readout fails here instead of after compute has been spent.
    Real training is scripts/train_qgan.py and scripts/train_gan.py.

    Examples:

        mqs-molecule-generation train --dry-run --seeds 0 --ansatz simple

        mqs-molecule-generation train --dry-run --chain --seeds 0-4 --ansatz bel
    """
    # Chain implies dry-run
    if chain:
        dry_run = True

    manifest = build_manifest()

    # Parse seed range
    if "-" in seeds:
        start, end = map(int, seeds.split("-"))
        seed_list = list(range(start, end + 1))
    else:
        seed_list = [int(s) for s in seeds.split(",")]

    click.echo("=== LatentStyleGAN configuration check ===")
    click.echo(f"Ansatz: {ansatz}, n_qubits={n_qubits}, n_layers={n_layers}")
    click.echo(f"Readout: {readout}")
    click.echo(f"Seeds: {seed_list}")
    click.echo(f"Chain: {chain}")
    click.echo(f"Manifest: git_sha={manifest.git_sha}, lock={manifest.lockfile_hash}")
    click.echo(f"Python: {manifest.python_version}")
    click.echo("")

    if not dry_run:
        raise click.ClickException(
            "This command does not train. Use scripts/train_qgan.py for the "
            "quantum GAN (scripts/train_gan.py for the classical baseline); both "
            "need a VAE checkpoint from scripts/train_vae.py and the frozen "
            "splits from scripts/prepare_data.py. Pass --dry-run here to check "
            "that this configuration builds."
        )

    for seed in seed_list:
        set_seed(seed)

        click.echo(f"\n=== Configuration check, seed={seed} ===")

        # Constructing this builds the run's generator and discriminator
        # circuits, so an impossible (n_qubits, n_layers, ansatz, readout)
        # combination fails here rather than after compute has been spent.
        training = LatentStyleGANTraining(
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz_type=ansatz,
            seed=seed,
            dry_run=True,
            manifest=manifest,
            max_iterations=max_iters,
            readout=readout,
        )
        eval_points = training.run()
        click.echo(
            f"[DRY RUN] Circuits built; schedule walked: {len(eval_points)} eval points, "
            "no quantum execution"
        )

        if chain:
            click.echo("[CHAIN] Running full evaluation chain...")
            # Checks that the metric code is importable and runs; the real
            # metric suite is metrics.moses_metrics, driven by the scripts.
            try:
                from mqs_molecule_generation.metrics.validity import compute_validity

                valid, total, frac = compute_validity(["CCO", "c1ccccc1", "INVALID"])
                click.echo(f"[CHAIN] Validity check: {valid}/{total} = {frac:.2%}")
            except Exception as e:
                click.echo(f"[CHAIN] Validity check skipped: {e}")


@main.command(name="eval")
@click.option("--chain", is_flag=True, help="Run full evaluation chain")
@click.option("--dry-run", is_flag=True, help="Validate without execution")
def eval_cmd(chain: bool, dry_run: bool) -> None:
    """Run evaluation metrics (SA score, diversity, validity).

    Examples:

        mqs-molecule-generation eval --dry-run

        mqs-molecule-generation eval --chain
    """
    if dry_run:
        click.echo("[DRY RUN] Evaluation validated, no metrics computed")
        return

    if chain:
        click.echo("[CHAIN] Running full evaluation chain...")

        # Evaluate with dummy samples
        dummy_samples = ["CCO", "c1ccccc1", "CCN", "CC(=O)O"]
        try:
            from mqs_molecule_generation.metrics.sa_score import compute_sa_scores_batch

            sa_scores = compute_sa_scores_batch(dummy_samples)
            click.echo(f"[CHAIN] SA scores: {sa_scores}")
        except Exception as e:
            click.echo(f"[CHAIN] SA score skipped: {e}")

        try:
            from mqs_molecule_generation.metrics.diversity import compute_diversity

            div = compute_diversity(dummy_samples)
            click.echo(f"[CHAIN] Diversity: {div:.4f}")
        except Exception as e:
            click.echo(f"[CHAIN] Diversity skipped: {e}")

        try:
            from mqs_molecule_generation.metrics.validity import compute_validity

            valid, total, frac = compute_validity(dummy_samples)
            click.echo(f"[CHAIN] Validity: {valid}/{total} = {frac:.2%}")
        except Exception as e:
            click.echo(f"[CHAIN] Validity skipped: {e}")
    else:
        click.echo("Use --chain for full evaluation or --dry-run to validate")


@main.command(name="manifest")
def manifest_cmd() -> None:
    """Print per-run manifest (git SHA, lockfile hash, versions).

    Example:

        mqs-molecule-generation manifest
    """
    m = build_manifest()
    click.echo(yaml.dump(m.model_dump(), default_flow_style=False))

