#!/usr/bin/env python
"""Draw one or more SMILES strings to a PNG.

    uv run python scripts/visualize_molecule.py "CC(=O)Oc1ccccc1C(=O)O"
    uv run python scripts/visualize_molecule.py --out aspirin.png "CC(=O)Oc1ccccc1C(=O)O"
    uv run python scripts/visualize_molecule.py --grid CCO c1ccccc1 "CC(=O)O"

For a run's generated samples use scripts/visualize_samples.py instead, which
reads a run's .smiles.txt and lays out a captioned grid.
"""

from __future__ import annotations

import argparse
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("smiles", nargs="+", help="One or more SMILES strings.")
    parser.add_argument(
        "--out",
        default="molecule.png",
        help="Output PNG path (default: molecule.png).",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Draw every input in one grid image instead of only the first.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=800,
        help="Side length in pixels of each molecule's cell (default: 800).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]  # RDKit's stubs omit this; see metrics/properties.py  # parse failures are reported below instead

    mols = []
    for smiles in args.smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"error: RDKit could not parse {smiles!r}", file=sys.stderr)
            return 1
        mols.append(mol)

    if args.grid:
        image = Draw.MolsToGridImage(
            mols,
            molsPerRow=min(len(mols), 4),
            subImgSize=(args.size, args.size),
            legends=list(args.smiles),
        )
        image.save(args.out)
    else:
        if len(mols) > 1:
            print(
                f"note: drawing only the first of {len(mols)} molecules; pass --grid for all",
                file=sys.stderr,
            )
        Draw.MolToFile(mols[0], args.out, size=(args.size, args.size))

    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
