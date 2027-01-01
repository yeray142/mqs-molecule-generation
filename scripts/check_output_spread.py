#!/usr/bin/env python
"""How much of the [-1, 1] output range does each ansatz actually reach?

    uv run python scripts/check_output_spread.py
    uv run python scripts/check_output_spread.py --runs-dir results/sig_v2

The hypothesis this tests. Our simple ansatz carries one parameterised rotation per qubit
per layer, which is what the paper's N_params table forces (2*n_qb*n_l); Figure 2 instead
draws four (RY RZ RY RZ). The entangler count is the same either way, so our circuit is
entangler-dominated at every depth -- 10 angles against 8 CX at two layers, 20 against 16
at four -- where the figure's would be 40 against 8 and 80 against 16. A circuit whose
entanglement outruns its rotational freedom drives each qubit's reduced state toward
maximally mixed, and a maximally mixed qubit has <Z> = <X> = 0. The generator's outputs
ARE those expectation values, so the symptom would be a shrinking output range as depth
grows: the generator can no longer place latents far from the origin.

That would explain the one place our results diverge from the paper's. The paper reports
the simple ansatz as essentially depth-independent (<Z0> -1.00 at n_l=2, -1.01 at n_l=4);
ours degrades about seventeen times more (-0.25 to -0.42), while BEL stays flat in both.
BEL should be immune, because its parameterised CRY ring adds rotational freedom with
every layer rather than fixed entanglers.

What is measured, per configuration:

  spread   mean over output dimensions of the standard deviation across noise samples.
           This is the quantity the hypothesis predicts: it falls toward 0 as the state
           scrambles. A pure product state under RY gives <Z> = cos(theta), which sweeps
           the full [-1, 1] as theta varies, so an unscrambled circuit has a large spread.
  reach    mean over dimensions of (max - min) across noise samples: the span actually
           used, out of the 2.0 available.
  absmax   the largest |output| seen anywhere. Near 1 means some input still drives a
           qubit close to a Z or X eigenstate; well below 1 means none can.
  cx/ang   structural ratio: fixed entangling gates divided by parameterised angles.
           Context for the numbers above, not a measurement.

Two independent passes:

  intrinsic   fresh random W (and b = 0) over --n-draws seeds, no training. This isolates
              the ARCHITECTURE: if the mechanism is real it shows up here, with no
              appeal to how training went.
  trained     the generators actually trained, loaded from <runs-dir>/*.generator.pt.
              Confirms the trained models inherited the architectural limit rather than
              working around it.

Reading the result. If `spread` falls markedly from n_l=2 to n_l=4 for simple but holds
for BEL, in BOTH passes, the mechanism is confirmed and our simple layout provably
diverges from the circuit the paper describes in prose. If both ansaetze hold their
spread, the depth divergence has some other cause and this hypothesis is dead.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from mqs_molecule_generation.models.quantum_generator import QuantumGenerator
from mqs_molecule_generation.training.gan_trainer import sample_noise

#: (ansatz, n_qubits, n_layers, readout) -- the configurations trained so far, plus the
#: 10-qubit single-readout pair for when those runs land.
DEFAULT_CONFIGS = (
    ("simple", 5, 2, "dual"),
    ("simple", 5, 4, "dual"),
    ("bel", 5, 2, "dual"),
    ("bel", 5, 4, "dual"),
    ("simple", 10, 2, "single"),
    ("bel", 10, 2, "single"),
)

RUN_RE = re.compile(
    r"^(?P<scenario>nominal|tuned)_qgan_(?P<ansatz>simple|bel)_q(?P<nq>\d+)_l(?P<nl>\d+)_"
    r"(?P<readout>single|dual)_seed_(?P<seed>\d+)\.generator\.pt$"
)


def spread_stats(gen: QuantumGenerator, n_noise: int, device) -> dict[str, float]:
    """Spread of the generator's outputs over n_noise random inputs."""
    with torch.no_grad():
        out = gen(sample_noise(n_noise, gen.noise_dim, device))
    return {
        "spread": float(out.std(dim=0).mean()),
        "reach": float((out.max(dim=0).values - out.min(dim=0).values).mean()),
        "absmax": float(out.abs().max()),
    }


def structural_ratio(gen: QuantumGenerator) -> str:
    names = [g.name for g in gen.ansatz.layout]
    fixed = sum(1 for n in names if n in ("CX", "H"))
    return f"{fixed}/{gen.ansatz.n_angles}"


def intrinsic(cfg, args, device) -> tuple[dict[str, float], dict[str, float], str]:
    """Average spread over --n-draws fresh random initialisations (no training)."""
    ansatz, n_qb, n_l, readout = cfg
    rows, ratio = [], ""
    for draw in range(args.n_draws):
        torch.manual_seed(1000 + draw)
        gen = QuantumGenerator(
            n_qb, n_l, ansatz, readout=readout, weight_init_std=args.weight_init_std
        ).to(device)
        ratio = ratio or structural_ratio(gen)
        rows.append(spread_stats(gen, args.n_noise, device))
    keys = rows[0].keys()
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    std = {
        k: (sum((r[k] - mean[k]) ** 2 for r in rows) / max(len(rows) - 1, 1)) ** 0.5 for k in keys
    }
    return mean, std, ratio


def trained(cfg, args, device) -> tuple[dict[str, float], dict[str, float], int] | None:
    """Same statistics for every trained seed of this configuration."""
    ansatz, n_qb, n_l, readout = cfg
    if args.runs_dir is None:
        return None
    rows = []
    for path in sorted(args.runs_dir.glob("*_qgan_*.generator.pt")):
        m = RUN_RE.match(path.name)
        if not m:
            continue
        if (m["ansatz"], int(m["nq"]), int(m["nl"]), m["readout"]) != (
            ansatz,
            n_qb,
            n_l,
            readout,
        ):
            continue
        meta_path = path.with_name(path.name.replace(".generator.pt", ".json"))
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        gen = QuantumGenerator(
            n_qb,
            n_l,
            ansatz,
            readout=readout,
            angle_mode=meta.get("angle_mode", "literal"),
            # Runs made before the circuit audit carry no flag; those used the old layouts.
            figure_layout=meta.get("figure_layout", False),
        ).to(device)
        blob = torch.load(path, map_location=device)
        gen.load_state_dict(blob.get("generator", blob))
        torch.manual_seed(7)  # same noise for every seed, so only the weights differ
        rows.append(spread_stats(gen, args.n_noise, device))
    if not rows:
        return None
    keys = rows[0].keys()
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    std = {
        k: (sum((r[k] - mean[k]) ** 2 for r in rows) / max(len(rows) - 1, 1)) ** 0.5 for k in keys
    }
    return mean, std, len(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=None,
                   help="directory of *.generator.pt from train_qgan.py (adds the trained pass)")
    p.add_argument("--n-noise", type=int, default=4096, help="noise samples per generator")
    p.add_argument("--n-draws", type=int, default=8, help="random initialisations, intrinsic pass")
    p.add_argument("--weight-init-std", type=float, default=1.0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    header = (
        f"{'ansatz':<7}{'nq':>3}{'nl':>3} {'readout':<8}{'npar':>5}{'cx/ang':>8}"
        f"{'intrinsic spread':>19}{'reach':>7}{'absmax':>8}"
        f"{'trained spread':>17}{'reach':>7}{'absmax':>8}{'seeds':>6}"
    )
    print(
        f"noise samples={args.n_noise}  random draws={args.n_draws}  "
        f"W~N(0,{args.weight_init_std:g})"
    )
    print(header)
    print("-" * len(header))

    results = {}
    for cfg in DEFAULT_CONFIGS:
        ansatz, n_qb, n_l, readout = cfg
        try:
            imean, istd, ratio = intrinsic(cfg, args, device)
        except Exception as exc:  # a config that cannot be built must not stop the sweep
            print(f"{ansatz:<7}{n_qb:>3}{n_l:>3} {readout:<8}  FAILED: {type(exc).__name__}: {exc}")
            continue
        gen = QuantumGenerator(n_qb, n_l, ansatz, readout=readout)
        npar = sum(q.numel() for q in gen.parameters())
        tr = trained(cfg, args, device)
        line = (
            f"{ansatz:<7}{n_qb:>3}{n_l:>3} {readout:<8}{npar:>5}{ratio:>8}"
            f"{imean['spread']:>12.4f} ±{istd['spread']:<5.4f}"
            f"{imean['reach']:>7.3f}{imean['absmax']:>8.3f}"
        )
        if tr is None:
            line += f"{'—':>17}{'—':>7}{'—':>8}{0:>6}"
        else:
            tmean, tstd, n = tr
            line += (
                f"{tmean['spread']:>10.4f} ±{tstd['spread']:<5.4f}"
                f"{tmean['reach']:>7.3f}{tmean['absmax']:>8.3f}{n:>6}"
            )
        print(line)
        results[cfg] = (imean, tr[0] if tr else None)

    print("\nDepth effect (n_l 2 -> 4, 5 qubits, dual readout):")
    for ansatz in ("simple", "bel"):
        a = results.get((ansatz, 5, 2, "dual"))
        b = results.get((ansatz, 5, 4, "dual"))
        if not (a and b):
            continue
        parts = [f"intrinsic {a[0]['spread']:.4f} -> {b[0]['spread']:.4f} "
                 f"({100 * (b[0]['spread'] / a[0]['spread'] - 1):+.0f}%)"]
        if a[1] and b[1]:
            parts.append(f"trained {a[1]['spread']:.4f} -> {b[1]['spread']:.4f} "
                         f"({100 * (b[1]['spread'] / a[1]['spread'] - 1):+.0f}%)")
        print(f"  {ansatz:<7} " + " | ".join(parts))
    print(
        "\nA large drop for simple with BEL holding steady confirms that our simple layout is "
        "entangler-dominated,\nand so differs from the circuit the paper's own Figure 2 draws. "
        "Both holding steady kills that explanation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
