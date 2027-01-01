#!/usr/bin/env python
"""Rank saved VAE checkpoints by how closely they behave like the paper's VAE.

    uv run python scripts/scan_vae_checkpoints.py --glob 'results/vae_runs/tuned_*.pt'
    uv run python scripts/scan_vae_checkpoints.py --glob 'results/vae_runs/*.pt' --n-sample 10000

Why this exists: the project currently picks a checkpoint by epoch number (epoch 200 was
chosen because epoch 999 had collapsed), which is indirect. Three of the ten significance
metrics (eps_d, eps_u, novelty) are saturated at ~0.999 for every model built on the
current checkpoint, so they carry no signal, and the tuned classical GAN does not
reproduce. Both point at the VAE rather than at the GANs. This script measures the
behaviour that actually matters and ranks every checkpoint on it.

For each checkpoint it reports:

  active       latent dimensions whose per-molecule mu has std > --active-threshold across
               real molecules. Posterior collapse shows up here first: a collapsed encoder
               ignores z, so every molecule gets nearly the same mu and the std goes to 0.
  exact        fraction of real molecules that survive encode -> greedy decode unchanged
               (canonical SMILES compared). The paper does not quote this, but it is the
               most direct test that the latent code carries the molecule.
  tanimoto     mean Tanimoto similarity between each real molecule and its reconstruction,
               a graded version of `exact` for the ones that miss.
  eps_v/eps_d/novelty/intdiv/...  the usual 10 significance metrics, computed on molecules
               decoded from z ~ N(0, I) -- exactly what eval_vae_reference.py does, so the
               numbers are directly comparable to the paper's "Tuned VAE" column.

Ranking: by distance to the paper's own Table 3 VAE row (eps_v 0.868, eps_d 0.605,
novelty 0.461, eps_u 0.993, filters 0.728, intdiv 0.896), normalised per metric. The
paper's VAE reproduces a training molecule roughly half the time (novelty 0.461), which
only a sharp, well-fit decoder does; a checkpoint whose novelty is pinned at 1.000 has a
decoder that never reproduces its training data, which is what saturates the metrics
downstream. --rank-by lets you sort on a single metric instead.

Property means (weight/SA/QED/LogP) are reported but NOT ranked on: Phase 0 established
that our MOSES subsample's property distribution differs from the paper's, so those
differences are a data artefact and would only add noise to the ranking.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from mqs_molecule_generation.data.moses import load_splits
from mqs_molecule_generation.metrics.moses_metrics import compute_significance_metrics
from mqs_molecule_generation.models.checkpoint_io import (
    load_tokenizer_for_checkpoint,
    load_vae_checkpoint,
)

#: Paper Table 3, "Tuned VAE" column. Only the six bounded fractions are used for ranking.
PAPER_VAE = {
    "eps_d": 0.605,
    "eps_v": 0.868,
    "eps_u": 0.993,
    "novelty": 0.461,
    "filters": 0.728,
    "intdiv": 0.896,
}
#: Per-metric scale for the normalised distance. Roughly "how much is a big miss", so that
#: novelty being 1.000 instead of 0.461 counts as the large failure it is, while eps_u
#: differing in the third decimal counts for almost nothing.
PAPER_VAE_SCALE = {
    "eps_d": 0.2,
    "eps_v": 0.1,
    "eps_u": 0.01,
    "novelty": 0.2,
    "filters": 0.1,
    "intdiv": 0.05,
}


@dataclass
class ScanRow:
    checkpoint: str
    scenario: str
    d_z: int
    n_active: int
    active_dims: list[int]
    mu_std_mean: float
    exact_fraction: float
    tanimoto_mean: float
    metrics: dict[str, float] = field(default_factory=dict)
    distance_to_paper: float = float("nan")
    error: str | None = None


def canonical(smiles_list: list[str]) -> list[str | None]:
    from rdkit import Chem

    out: list[str | None] = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        out.append(Chem.MolToSmiles(mol) if mol is not None else None)
    return out


def tanimoto(a: str, b: str) -> float | None:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return float(DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma), gen.GetFingerprint(mb)))


def encode_mu_chunked(vae, smiles: list[str], device, batch_size: int = 512) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for start in range(0, len(smiles), batch_size):
            batch = smiles[start : start + batch_size]
            x = [
                torch.tensor(
                    vae.tokenizer.encode(s, add_bos=True, add_eos=True),
                    dtype=torch.long,
                    device=device,
                )
                for s in batch
            ]
            chunks.append(vae.encode_mu(x))
    return torch.cat(chunks, dim=0)


def reconstruct(vae, smiles: list[str], device, max_len: int, batch_size: int = 256):
    """Encode then GREEDY-decode; returns (exact_fraction, mean_tanimoto)."""
    originals = canonical(smiles)
    n_exact, sims = 0, []
    with torch.no_grad():
        for start in range(0, len(smiles), batch_size):
            batch = smiles[start : start + batch_size]
            mu = encode_mu_chunked(vae, batch, device)
            decoded = vae.sample(len(batch), max_len=max_len, z=mu, greedy=True)
            for original, got in zip(originals[start : start + batch_size], decoded, strict=True):
                if original is None:
                    continue
                recon = canonical([got])[0]
                if recon is not None and recon == original:
                    n_exact += 1
                    sims.append(1.0)
                else:
                    sim = tanimoto(original, got) if got else None
                    sims.append(sim if sim is not None else 0.0)
    n = sum(1 for o in originals if o is not None)
    return (n_exact / max(n, 1), sum(sims) / max(len(sims), 1))


def distance_to_paper(metrics: dict[str, float]) -> float:
    total = 0.0
    for name, target in PAPER_VAE.items():
        if name not in metrics:
            return float("nan")
        total += abs(metrics[name] - target) / PAPER_VAE_SCALE[name]
    return total / len(PAPER_VAE)


def scan_one(path: Path, args, train_smiles, recon_smiles, device) -> ScanRow:
    try:
        tokenizer = load_tokenizer_for_checkpoint(path, args.vae_vocab, args.processed_dir)
        vae = load_vae_checkpoint(path, tokenizer, args.scenario, device)
    except Exception as exc:  # one bad checkpoint must not stop the scan
        return ScanRow(path.name, args.scenario, -1, -1, [], float("nan"), float("nan"),
                       float("nan"), error=f"{type(exc).__name__}: {exc}")

    d_z = vae.q_mu.out_features
    mu = encode_mu_chunked(vae, recon_smiles, device)
    per_dim_std = mu.std(dim=0)
    active = [i for i, s in enumerate(per_dim_std.tolist()) if s > args.active_threshold]

    exact, tani = reconstruct(vae, recon_smiles, device, args.max_len)

    generated = vae.sample(args.n_sample, max_len=args.max_len)
    metrics = compute_significance_metrics(generated, train_smiles)

    return ScanRow(
        checkpoint=path.name,
        scenario=args.scenario,
        d_z=d_z,
        n_active=len(active),
        active_dims=active,
        mu_std_mean=float(per_dim_std.mean()),
        exact_fraction=exact,
        tanimoto_mean=tani,
        metrics=metrics,
        distance_to_paper=distance_to_paper(metrics),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--glob", default="results/vae_runs/tuned_*.pt",
                   help="checkpoints to scan (quote it so the shell does not expand it)")
    p.add_argument("--scenario", choices=["nominal", "tuned"], default="tuned",
                   help="architecture the checkpoints were trained with")
    p.add_argument("--vae-vocab", type=Path, default=None)
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--n-recon", type=int, default=500,
                   help="real molecules used for the active-dims and reconstruction tests")
    p.add_argument("--n-sample", type=int, default=5000,
                   help="prior samples for the significance metrics (30000 for a final number)")
    p.add_argument("--max-len", type=int, default=100)
    p.add_argument("--active-threshold", type=float, default=0.1)
    p.add_argument("--rank-by", default="distance",
                   help="'distance' (default) or any metric name, e.g. eps_v")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("results/vae_scan.json"))
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    paths = sorted(Path().glob(args.glob))
    # A tokenizer/history file sitting next to the checkpoints is not a checkpoint.
    paths = [q for q in paths if q.suffix == ".pt" and "generator" not in q.name]
    if not paths:
        print(f"No checkpoints matched {args.glob!r}", file=sys.stderr)
        return 1

    train_smiles, _ = load_splits(args.processed_dir)
    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(train_smiles), generator=g)[: args.n_recon].tolist()
    recon_smiles = [train_smiles[i] for i in idx]
    print(
        f"Scanning {len(paths)} checkpoint(s) | scenario={args.scenario} | "
        f"{args.n_recon} molecules for reconstruction, {args.n_sample} prior samples\n"
    )

    rows: list[ScanRow] = []
    for path in paths:
        print(f"--- {path.name}")
        row = scan_one(path, args, train_smiles, recon_smiles, device)
        rows.append(row)
        if row.error:
            print(f"    FAILED: {row.error}\n")
            continue
        print(
            f"    active {row.n_active}/{row.d_z} | exact {row.exact_fraction:.1%} | "
            f"tanimoto {row.tanimoto_mean:.3f} | eps_v {row.metrics['eps_v']:.3f} | "
            f"novelty {row.metrics['novelty']:.3f} | distance {row.distance_to_paper:.2f}\n"
        )

    ok = [r for r in rows if r.error is None]
    if not ok:
        print("Every checkpoint failed to load.", file=sys.stderr)
        return 1

    if args.rank_by == "distance":
        ok.sort(key=lambda r: r.distance_to_paper)
        ranked_by = "distance to the paper's VAE row (lower is better)"
    else:
        ok.sort(key=lambda r: -r.metrics.get(args.rank_by, float("-inf")))
        ranked_by = f"{args.rank_by}, highest first"

    print(f"\nRanked by {ranked_by}\n")
    header = (
        f"{'checkpoint':<42} {'act':>5} {'exact':>7} {'tani':>6} {'eps_v':>7} {'eps_d':>7} "
        f"{'novel':>7} {'eps_u':>7} {'filt':>7} {'intdiv':>7} {'dist':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in ok:
        m = r.metrics
        print(
            f"{r.checkpoint:<42} {r.n_active:>2}/{r.d_z:<2} {r.exact_fraction:>6.1%} "
            f"{r.tanimoto_mean:>6.3f} {m['eps_v']:>7.3f} {m['eps_d']:>7.3f} "
            f"{m['novelty']:>7.3f} {m['eps_u']:>7.3f} {m['filters']:>7.3f} "
            f"{m['intdiv']:>7.3f} {r.distance_to_paper:>7.2f}"
        )
    print(
        f"{'PAPER (Table 3, tuned VAE)':<42} {'-':>5} {'-':>7} {'-':>6} "
        f"{PAPER_VAE['eps_v']:>7.3f} {PAPER_VAE['eps_d']:>7.3f} {PAPER_VAE['novelty']:>7.3f} "
        f"{PAPER_VAE['eps_u']:>7.3f} {PAPER_VAE['filters']:>7.3f} {PAPER_VAE['intdiv']:>7.3f} "
        f"{0.0:>7.2f}"
    )

    best = ok[0]
    print(f"\nClosest to the paper: {best.checkpoint}")
    if best.n_active < best.d_z:
        print(
            f"  WARNING: only {best.n_active}/{best.d_z} latent dimensions are active. "
            "The GAN can only ever learn the active subspace."
        )
    if best.metrics["novelty"] > 0.9:
        print(
            f"  WARNING: novelty {best.metrics['novelty']:.3f} vs the paper's 0.461. This "
            "decoder essentially never reproduces a training molecule, which is what pins "
            "eps_d/eps_u/novelty near 1.0 for every model downstream and leaves those three "
            "metrics carrying no signal in the Z0 comparison."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scenario": args.scenario,
                "n_recon": args.n_recon,
                "n_sample": args.n_sample,
                "paper_vae": PAPER_VAE,
                "rows": [asdict(r) for r in rows],
            },
            indent=2,
        )
    )
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
