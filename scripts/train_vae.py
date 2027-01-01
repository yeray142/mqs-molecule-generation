#!/usr/bin/env python
"""Train the VAE for the Table 8 epoch-count study (paper Supp. §2).

    uv run python scripts/train_vae.py --n-epochs 100 --seed 0
    uv run python scripts/train_vae.py --n-epochs 250 --seed 0
    uv run python scripts/train_vae.py --n-epochs 800 --seed 0
    uv run python scripts/train_vae.py --n-epochs 1000 --seed 0

Requires torch and the frozen train/valid splits from
scripts/prepare_data.py.

--scenario defaults to NOMINAL (constant lr=3e-4), because the paper's own
Table 8 study is explicitly done on the nominal VAE ("Figure 13 ... for the
nominal VAE"), not the tuned one. The GAN scripts want the other one: Table 3
always references the TUNED VAE, so produce that checkpoint with
``--scenario tuned --n-epochs 1000``. The scenario goes into the run name, so
the two never overwrite each other.

This is real training: expect it to take a non-trivial amount of wall-clock
time (the paper reports 9m-53m on an A100 GPU for 100-1000 epochs; CPU-only
will be much slower). Writes:

  - results/vae_runs/<scenario>_n_ep_<N>_seed_<S>.json    -- metrics for check_table8.py
  - results/vae_runs/<scenario>_n_ep_<N>_seed_<S>.pt      -- FINAL model checkpoint
  - results/vae_runs/<scenario>_n_ep_<N>_seed_<S>.epoch<E>.pt -- INTERMEDIATE
    checkpoints (see --checkpoint-every) -- important insurance: training can
    destabilise well after reaching a good point (observed directly in the
    tuned scenario: smooth convergence for ~90 epochs, then a KL-explosion
    feedback loop with no recovery over the following ~100+ epochs -- see
    docs/paper_mapping.md). Without these, only the possibly-worse final
    epoch's state would be recoverable.
  - results/vae_runs/<scenario>_n_ep_<N>_seed_<S>.vocab.json -- exact tokenizer vocabulary,
    needed to correctly reload the checkpoint later (scripts/reconstruct.py)
  - results/vae_runs/<scenario>_n_ep_<N>_seed_<S>.history.csv -- per-epoch loss/kl_loss/
    recon_loss/kl_weight/lr (train and, since a val split is always passed
    here, eval rows too), for plotting convergence after the fact -- the
    fastest way to spot the instability above before it wastes more compute

By default every epoch's metrics are also printed live during training (via
the tqdm progress bar's postfix) and as a permanent line to stdout -- use
--log-every N to print less often on a long run, or --log-every 0 to print
nothing and rely on the CSV file only.

A single scalar Wasserstein distance can't distinguish "the decoder
genuinely reconstructs the test distribution well" from "the decoder has
collapsed onto a narrow band of generic molecules that happens to sit near
the test set's center" -- both would show up as a suspiciously small W(X).
This script also prints and saves per-property distribution summaries
(mean/std/min/max for both the test set and the generated set) and a sample
of actual generated SMILES, so that distinction is checkable directly rather
than inferred from the aggregate number alone.

Use --checkpoint-in to re-run this diagnostic on an already-trained model
without paying the training cost again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from mqs_molecule_generation.data.moses import load_splits
from mqs_molecule_generation.data.tokenizer import SmilesTokenizer
from mqs_molecule_generation.metrics.moses_metrics import (
    compute_property_report,
    compute_wasserstein_report,
)
from mqs_molecule_generation.models.vae import VAE, VAEConfig
from mqs_molecule_generation.training.trainer_config import TrainerConfig
from mqs_molecule_generation.training.vae_trainer import VAETrainer, build_collate_fn


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _distribution_summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def print_distribution_comparison(valid_report, generated_report) -> dict[str, dict]:
    """Print (and return) mean/std/min/max for each property, test vs generated."""
    print("\nPer-property distribution: test set vs generated sample")
    header = (
        f"{'property':<8} {'sample':<10} {'n':>6} {'mean':>10} {'std':>10} {'min':>10} {'max':>10}"
    )
    print(header)
    print("-" * len(header))

    summaries: dict[str, dict] = {}
    for label, test_vals, gen_vals in (
        ("LogP", valid_report.logp, generated_report.logp),
        ("SA", valid_report.sa, generated_report.sa),
        ("QED", valid_report.qed, generated_report.qed),
        ("Weight", valid_report.weight, generated_report.weight),
    ):
        test_summary = _distribution_summary(test_vals)
        gen_summary = _distribution_summary(gen_vals)
        summaries[label] = {"test": test_summary, "generated": gen_summary}
        for sample_name, s in (("test", test_summary), ("generated", gen_summary)):
            print(
                f"{label:<8} {sample_name:<10} {s['n']:>6} {s['mean']:>10.4f} "
                f"{s['std']:>10.4f} {s['min']:>10.4f} {s['max']:>10.4f}"
            )
    return summaries


def check_uniqueness(generated: list[str]) -> dict[str, Any]:
    """Fraction of raw strings and canonical molecules that are unique.

    Values are mostly floats, but "most_common_canonical" is a list of
    (smiles, count) pairs -- hence the Any.

    Low uniqueness (many repeated strings, or many strings collapsing to a
    handful of canonical molecules) is the classic mode-collapse signature
    that a small Wasserstein distance alone would not reveal.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]  # RDKit's stubs omit this; see metrics/properties.py

    n = len(generated)
    distinct_strings = len(set(generated))
    canonical = [Chem.MolToSmiles(m) for m in (Chem.MolFromSmiles(s) for s in generated) if m]
    distinct_canonical = len(set(canonical))

    from collections import Counter

    most_common = Counter(canonical).most_common(5) if canonical else []

    return {
        "n_generated": n,
        "distinct_raw_strings": distinct_strings,
        "distinct_raw_fraction": distinct_strings / n if n else float("nan"),
        "n_valid_canonical": len(canonical),
        "distinct_canonical": distinct_canonical,
        "distinct_canonical_fraction": distinct_canonical / len(canonical)
        if canonical
        else float("nan"),
        "most_common_canonical": most_common,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-epochs", type=int, required=True, choices=[100, 250, 800, 1000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scenario",
        choices=["nominal", "tuned"],
        default="nominal",
        help="paper Table 1 scenario (default nominal, matching the Table 8 study)",
    )
    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/vae_runs"))
    parser.add_argument("--n-eval-samples", type=int, default=5000)
    parser.add_argument("--n-example-smiles", type=int, default=20)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--checkpoint-in",
        type=Path,
        default=None,
        help="load an already-trained checkpoint instead of training (re-run diagnostics only)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="print full metrics every N epochs (default: every epoch); 0 disables printed lines",
    )
    stability = parser.add_argument_group(
        "stability overrides",
        "Deviations from the paper's Table 1 settings, for diagnosing the tuned scenario's "
        "KL explosion (~epoch 207 of 1000). Anything left unset keeps the paper's value, and "
        "every override is recorded in the run's JSON.",
    )
    stability.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="stop after N epochs WITHOUT compressing the schedules: epoch k sees the same lr "
        "and KL weight it would in the full --n-epochs run. Use this for short diagnostic "
        "runs; lowering --n-epochs instead would change the lr at the epoch that failed.",
    )
    stability.add_argument(
        "--lr-start", type=float, default=None, help="override peak lr (tuned default: 1e-3)"
    )
    stability.add_argument(
        "--lr-end", type=float, default=None, help="override final lr (tuned default: 1e-5)"
    )
    stability.add_argument(
        "--clip-grad",
        type=float,
        default=None,
        help="override the gradient-clipping threshold (paper: 50)",
    )
    stability.add_argument(
        "--kl-w-end",
        type=float,
        default=None,
        help="override the final KL weight (MOSES default: 0.05)",
    )
    stability.add_argument(
        "--run-name",
        default=None,
        help="output basename, so variants do not overwrite each other "
        "(default: <scenario>_n_ep_<N>_seed_<S>)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help=(
            "save an intermediate checkpoint every N epochs (default: ~20 "
            "checkpoints spread across the run); 0 disables. Cheap insurance "
            "against training destabilising after a good point is reached -- "
            "see docs/paper_mapping.md for why this matters for the tuned "
            "scenario specifically"
        ),
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = torch.device(args.device)

    train_smiles, valid_smiles = load_splits(args.processed_dir)
    print(f"Loaded {len(train_smiles)} train / {len(valid_smiles)} valid molecules")

    tokenizer = SmilesTokenizer.from_data(train_smiles)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    config = (
        VAEConfig.nominal(d_z=args.latent_dim)
        if args.scenario == "nominal"
        else VAEConfig.tuned(d_z=args.latent_dim)
    )
    model = VAE(tokenizer, config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"VAE parameter count: {n_params:,}")

    elapsed = 0.0
    history = None
    trainer_config = (
        TrainerConfig.nominal(n_epochs=args.n_epochs)
        if args.scenario == "nominal"
        else TrainerConfig.tuned(n_epochs=args.n_epochs)
    )

    overrides = {
        name: value
        for name, value in (
            ("lr_start", args.lr_start),
            ("lr_end", args.lr_end),
            ("clip_grad", args.clip_grad),
            ("kl_w_end", args.kl_w_end),
        )
        if value is not None
    }
    if overrides:
        trainer_config = replace(trainer_config, **overrides)
        print("Stability overrides (deviations from the paper): " + ", ".join(
            f"{k}={v:g}" for k, v in overrides.items()
        ))

    if args.checkpoint_in is not None:
        print(f"Loading checkpoint from {args.checkpoint_in} (skipping training)")
        model.load_state_dict(torch.load(args.checkpoint_in, map_location=device))
    else:
        collate = build_collate_fn(tokenizer, device=device)
        # A plain list is a valid map-style dataset (it has __getitem__ and
        # __len__), which torch documents but its stubs do not express: they
        # require a torch.utils.data.Dataset subclass.
        train_loader: DataLoader[str] = DataLoader(
            train_smiles,  # type: ignore[arg-type]
            batch_size=64,
            shuffle=True,
            collate_fn=collate,
        )
        val_loader: DataLoader[str] = DataLoader(
            valid_smiles,  # type: ignore[arg-type]
            batch_size=64,
            shuffle=False,
            collate_fn=collate,
        )

        trainer = VAETrainer(trainer_config)
        n_run = min(trainer_config.n_epoch, args.max_epochs or trainer_config.n_epoch)
        print(
            f"Training for {n_run} epochs on the {trainer_config.n_epoch}-epoch schedule "
            f"({args.scenario}, lr {trainer_config.lr_start:g} -> {trainer_config.lr_end:g}, "
            f"clip {trainer_config.clip_grad:g}, kl_w_end {trainer_config.kl_w_end:g})..."
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_name = args.run_name or f"{args.scenario}_n_ep_{args.n_epochs}_seed_{args.seed}"
        csv_path = args.output_dir / f"{run_name}.history.csv"

        checkpoint_every = (
            args.checkpoint_every
            if args.checkpoint_every is not None
            else max(1, (args.max_epochs or trainer_config.n_epoch) // 20)
        )

        def save_checkpoint(model_to_save, epoch: int) -> None:
            path = args.output_dir / f"{run_name}.epoch{epoch:04d}.pt"
            torch.save(model_to_save.state_dict(), path)
            print(f"  (checkpoint saved: {path})")

        start = time.time()
        history = trainer.fit(
            model,
            train_loader,
            val_loader,
            log_every=args.log_every,
            csv_path=csv_path,
            checkpoint_fn=save_checkpoint if checkpoint_every > 0 else None,
            checkpoint_every=checkpoint_every,
            max_epochs=args.max_epochs,
        )
        elapsed = time.time() - start
        print(f"Training finished in {elapsed / 60:.1f} min")
        print(f"Wrote per-epoch metrics to {csv_path}")

    print(f"Sampling {args.n_eval_samples} molecules for evaluation...")
    model.eval()
    generated = model.sample(args.n_eval_samples, max_len=args.max_len)

    valid_report = compute_property_report(valid_smiles)
    generated_report = compute_property_report(generated)
    wasserstein = compute_wasserstein_report(reference=valid_report, sample=generated_report)

    distribution_summary = print_distribution_comparison(valid_report, generated_report)
    uniqueness = check_uniqueness(generated)

    print("\nUniqueness check (mode-collapse signature):")
    print(f"  distinct raw strings:      {uniqueness['distinct_raw_fraction']:.1%}")
    print(f"  distinct canonical mols:   {uniqueness['distinct_canonical_fraction']:.1%}")
    if uniqueness["most_common_canonical"]:
        print("  most common generated molecules:")
        for smi, count in uniqueness["most_common_canonical"]:
            print(f"    {count:>5}x  {smi}")

    rng = np.random.default_rng(args.seed)
    example_idx = rng.choice(
        len(generated), size=min(args.n_example_smiles, len(generated)), replace=False
    )
    examples = [generated[i] for i in example_idx]
    print(f"\n{len(examples)} example generated SMILES:")
    for smi in examples:
        print(f"  {smi!r}")

    results = {
        "n_epochs_requested": args.n_epochs,
        "max_epochs": args.max_epochs,
        "stability_overrides": overrides,
        "n_epochs_actual": trainer_config.n_epoch,
        "seed": args.seed,
        "latent_dim": args.latent_dim,
        "n_params": n_params,
        "vocab_size": tokenizer.vocab_size,
        "train_size": len(train_smiles),
        "valid_size": len(valid_smiles),
        "n_eval_samples": args.n_eval_samples,
        "elapsed_seconds": elapsed,
        "final_train_loss": history[-2].loss if history is not None else None,
        "final_val_loss": history[-1].loss if history is not None else None,
        "metrics": {
            "IntDiv": generated_report.int_div,
            "W(LogP)": wasserstein.logp,
            "W(SA)": wasserstein.sa,
            "W(QED)": wasserstein.qed,
            "W(Weight)": wasserstein.weight,
            "validity": generated_report.validity,
        },
        "distribution_summary": distribution_summary,
        "uniqueness": uniqueness,
        "example_smiles": examples,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.run_name or f"{args.scenario}_n_ep_{args.n_epochs}_seed_{args.seed}"
    out_path = args.output_dir / f"{out_name}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")

    if args.checkpoint_in is None:
        ckpt_path = args.output_dir / f"{out_name}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Wrote {ckpt_path}")

        vocab_path = (
            args.output_dir / f"{out_name}.vocab.json"
        )
        tokenizer.save(vocab_path)
        print(f"Wrote {vocab_path}")

    print()
    print(json.dumps(results["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
