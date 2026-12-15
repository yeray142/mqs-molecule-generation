#!/usr/bin/env python
"""Tiered electronic-structure benchmark (Phase 2b) -- Tier A: small drug-like organics.

    # see the grid without building anything (no PennyLane needed)
    uv run python scripts/bench_chem.py --tier a --plan-only

    # build every Tier A cell that fits, smallest basis first
    uv run python scripts/bench_chem.py --tier a --basis sto-3g

    # the full three-axis sweep
    uv run python scripts/bench_chem.py --tier a \\
        --basis sto-3g 6-31g cc-pvdz --qubit-budget 5 10 15

    # sweep the active-space axis INSIDE each budget rather than filling it
    uv run python scripts/bench_chem.py --tier a --active-orbitals 2 3 4 5

This is the chemistry track. It does not touch the VAE/GAN pipeline, and the
"qubit budget" here is a Hamiltonian register ceiling, not the quantum
generator's n_qb. See docs/benchmark_tiers.md.

Start with ``--plan-only``. It costs nothing, needs no PennyLane, and tells you
exactly which cells exist and which are skipped and why -- including that benzene
at cc-pVDZ has a 240-spin-orbital full space, so every budget there correlates a
few percent of it.

Cost warning, measured not guessed: a cell's build time is dominated by the
Hartree-Fock solve over the FULL basis, which happens before the active-space
truncation. So an 8-qubit benzene/cc-pVDZ cell is not cheap just because its
register is small. ``--max-spin-orbitals`` refuses cells whose full space exceeds
a threshold, which is the knob to use when a sweep must finish in bounded time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mqs_molecule_generation.chem.active_space import QubitMapping
from mqs_molecule_generation.chem.basis import BASIS_ORDER
from mqs_molecule_generation.chem.hamiltonian import (
    BUILD_METHODS,
    OPEN_SHELL_METHODS,
    HamiltonianBuildError,
    build_hamiltonian,
    estimate_build_seconds,
    thread_warning,
)
from mqs_molecule_generation.chem.molecules import (
    OPEN_SHELL_VALIDATION,
    Tier,
    missing_inputs,
    molecules_in_tier,
)
from mqs_molecule_generation.chem.resources import ResourceReport, write_table
from mqs_molecule_generation.chem.sweep import (
    DEFAULT_QUBIT_BUDGETS,
    enumerate_sweep,
    summarise,
)

TIER_ALIASES = {
    "a": Tier.A_SMALL_ORGANICS,
    "b": Tier.B_METAL_CENTRES,
    "c": Tier.C_STRONGLY_CORRELATED,
}


def pennylane_version() -> str | None:
    try:
        import pennylane as qml

        return str(qml.version())
    except Exception:
        return None


def _validate_open_shell(method: str) -> int:
    """Build the O2 triplet case and report. Exercises the whole open-shell path."""
    version = pennylane_version()
    if version is None:
        print("PennyLane is not importable; install with `uv sync --extra pennylane`.",
              file=sys.stderr)
        return 2
    if method not in OPEN_SHELL_METHODS:
        print(f"--validate-open-shell needs an open-shell backend; {method!r} is not "
              f"one. Re-run with --method openfermion.", file=sys.stderr)
        return 2

    cells = enumerate_sweep([OPEN_SHELL_VALIDATION], bases=["sto-3g"], qubit_budgets=[10])
    cell = cells[0]
    print(f"PennyLane {version}, backend {method}")
    print(f"  {cell.describe()}\n")
    try:
        result = build_hamiltonian(cell, method=method)
    except HamiltonianBuildError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("\nThe open-shell path does not work here, so no Tier B molecule will "
              "build regardless of its geometry or active space.", file=sys.stderr)
        return 1

    print(f"  {result.n_qubits} qubits, {result.n_terms_significant} significant terms "
          f"(raw {result.n_terms}), core-free 1-norm "
          f"{result.coefficient_one_norm_core_free:.2f}, {result.build_seconds:.1f}s")
    ok = result.n_qubits == 8 and result.n_terms == 81
    if ok:
        print("\nPASS: open-shell path works (8 qubits, 81 terms as expected). "
              "Tier B is blocked only on its chemistry inputs.")
        return 0
    print(f"\nUNEXPECTED: expected 8 qubits and 81 terms, got {result.n_qubits} and "
          f"{result.n_terms}. The path runs but does not reproduce the reference "
          f"result, so check the PennyLane/openfermion versions before trusting Tier B "
          f"numbers.", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tier", choices=sorted(TIER_ALIASES), default="a")
    p.add_argument(
        "--molecules", nargs="+", default=None,
        help="restrict to these registry names (default: the whole tier)",
    )
    p.add_argument("--basis", nargs="+", default=list(BASIS_ORDER))
    p.add_argument("--qubit-budget", nargs="+", type=int, default=list(DEFAULT_QUBIT_BUDGETS))
    p.add_argument(
        "--active-orbitals", nargs="+", type=int, default=None,
        help="explicit active-space sizes to sweep inside each budget (default: fill it)",
    )
    p.add_argument(
        "--mapping", choices=[m.value for m in QubitMapping],
        default=QubitMapping.JORDAN_WIGNER.value,
    )
    p.add_argument(
        "--method", choices=list(BUILD_METHODS), default="dhf",
        help="electronic-structure backend. dhf (default) needs no extra package but "
             "scales as N^4 in basis functions: benzene/pyrazine take ~15 MIN PER CELL. "
             "pyscf does the same cell in seconds (needs `uv pip install pyscf`). Qubit "
             "and term counts are identical between them; the coefficient 1-norm is not "
             "comparable across them for molecules with degenerate frontier orbitals.",
    )
    p.add_argument(
        "--validate-open-shell", action="store_true",
        help="build the O2 triplet validation case and exit. Confirms the openfermion "
             "backend works here, which every Tier B molecule needs. Run this before "
             "commissioning geometries for the metal clusters.",
    )
    p.add_argument(
        "--plan-only", action="store_true",
        help="print the grid and exit without building any Hamiltonian",
    )
    p.add_argument(
        "--max-spin-orbitals", type=int, default=None,
        help="skip cells whose FULL space exceeds this (build cost scales with it, "
             "not with the active space)",
    )
    p.add_argument(
        "--skip-load-data", action="store_true",
        help="skip molecules needing PennyLane load_data=True (i.e. network): CH2S",
    )
    p.add_argument(
        "--geometry-file", type=Path, default=None,
        help="XYZ file for a molecule whose geometry this repo does not hold (all of "
             "Tier B). Angstrom, standard XYZ. Required for tier b.",
    )
    p.add_argument(
        "--active-space", nargs=2, type=int, default=None, metavar=("ELECTRONS", "ORBITALS"),
        help="explicit active space, required for tier b: it must be chosen around the "
             "metal d manifold rather than by frontier energy order.",
    )
    p.add_argument(
        "--confirm-spin-state", action="store_true",
        help="assert that the molecule's charge and multiplicity have been checked for "
             "this experiment. Tier B ships placeholders and refuses to build without this.",
    )
    p.add_argument("--output-dir", type=Path, default=Path("results/chem_bench"))
    p.add_argument("--table", type=Path, default=None, help="also write a combined CSV here")
    p.add_argument(
        "--continue-on-error", action="store_true",
        help="record a failed build and carry on instead of stopping",
    )
    args = p.parse_args(argv)

    if args.validate_open_shell:
        return _validate_open_shell(args.method)

    tier = TIER_ALIASES[args.tier]
    try:
        molecules = molecules_in_tier(tier)
    except NotImplementedError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Tier B/C: apply the supplied chemistry inputs, then refuse anything still missing.
    if args.geometry_file or args.active_space or args.confirm_spin_state:
        from dataclasses import replace as _replace

        molecules = tuple(
            _replace(
                m,
                geometry_file=args.geometry_file or m.geometry_file,
                required_active_space=(
                    tuple(args.active_space) if args.active_space else m.required_active_space
                ),
                chemistry_confirmed=m.chemistry_confirmed or args.confirm_spin_state,
            )
            for m in molecules
        )

    if args.molecules:
        wanted = set(args.molecules)
        unknown = wanted - {m.name for m in molecules}
        if unknown:
            p.error(f"not in tier {args.tier}: {sorted(unknown)}")
        molecules = tuple(m for m in molecules if m.name in wanted)

    blocked = {m.name: missing_inputs(m) for m in molecules}
    blocked = {name: gaps for name, gaps in blocked.items() if gaps}
    if blocked:
        print(f"Tier {args.tier.upper()}: {len(blocked)} molecule(s) need inputs that "
              f"cannot be defaulted:\n", file=sys.stderr)
        for name, gaps in blocked.items():
            print(f"  {name}:", file=sys.stderr)
            for gap in gaps:
                print(f"    - {gap}", file=sys.stderr)
        print(
            "\nThese are chemistry decisions, not missing code. A spin state or active "
            "space picked by default would still produce numbers, which is the problem: "
            "see docs/benchmark_tiers.md section 6.",
            file=sys.stderr,
        )
        if not args.plan_only:
            return 2
        print("\n(--plan-only: sizing below uses the placeholder values.)\n", file=sys.stderr)

    cells = enumerate_sweep(
        molecules,
        bases=args.basis,
        qubit_budgets=args.qubit_budget,
        mapping=args.mapping,
        active_orbital_sizes=args.active_orbitals,
    )

    if args.max_spin_orbitals is not None:
        from dataclasses import replace

        cells = [
            c if c.n_spin_orbitals_full <= args.max_spin_orbitals
            else replace(
                c, active_space=None,
                skip_reason=(
                    f"full space is {c.n_spin_orbitals_full} spin orbitals, over the "
                    f"--max-spin-orbitals limit of {args.max_spin_orbitals}"
                ),
            )
            for c in cells
        ]

    if args.skip_load_data:
        from dataclasses import replace

        cells = [
            c if not c.molecule.requires_load_data
            else replace(
                c, active_space=None,
                skip_reason="needs PennyLane load_data=True and --skip-load-data was given",
            )
            for c in cells
        ]

    print(f"Tier {args.tier.upper()} grid: {len(molecules)} molecules x {len(args.basis)} bases "
          f"x {len(args.qubit_budget)} budgets")
    print(summarise(cells))

    # Cost estimate BEFORE building, so a quarter-hour-per-cell backend choice is a
    # visible decision rather than something discovered by watching a stalled run.
    runnable = [c for c in cells if c.runnable]
    estimates = [
        (c, estimate_build_seconds(c.n_spatial_orbitals_full, args.method)) for c in runnable
    ]
    total = sum(seconds for _, seconds in estimates)
    print(f"\nEstimated build time with --method {args.method}: "
          f"{total / 60:.0f} min total over {len(runnable)} cells "
          f"(order of magnitude only)")
    worst = sorted(estimates, key=lambda pair: -pair[1])[:3]
    for cell, seconds in worst:
        if seconds > 120:
            print(f"  SLOW: {cell.cell_id()} ~{seconds / 60:.0f} min "
                  f"({cell.n_spatial_orbitals_full} basis functions)")
    open_shell = sorted({c.molecule.name for c in runnable if c.molecule.multiplicity != 1})
    if open_shell and args.method not in OPEN_SHELL_METHODS:
        print(
            f"\n  WRONG BACKEND: {', '.join(open_shell)} "
            f"{'is' if len(open_shell) == 1 else 'are'} open-shell (multiplicity > 1), "
            f"and {args.method!r} cannot build "
            f"{'it' if len(open_shell) == 1 else 'them'} at all -- the estimate above "
            f"is meaningless for {'it' if len(open_shell) == 1 else 'them'}. "
            f"Use --method openfermion."
        )
    elif args.method == "dhf" and total > 600:
        print("  dhf is N^4 in basis functions. `--method pyscf` builds the same "
              "cells in seconds; `--max-spin-orbitals` drops the big ones.")

    if args.plan_only:
        print("\n--plan-only: nothing was built.")
        return 0

    version = pennylane_version()
    if version is None:
        print("\nERROR: PennyLane is not importable; install it with "
              "`uv sync --extra pennylane`, or re-run with --plan-only.", file=sys.stderr)
        return 2
    for multiplicity in sorted({c.molecule.multiplicity for c in cells if c.runnable}):
        warning = thread_warning(multiplicity)
        if warning:
            print(f"\nWARNING: {warning}", file=sys.stderr)
            break

    print(f"\nPennyLane {version}; building {sum(1 for c in cells if c.runnable)} cells\n")

    reports: list[ResourceReport] = []
    failures = 0
    for cell in cells:
        if not cell.runnable:
            reports.append(ResourceReport.from_cell(cell, pennylane_version=version))
            continue
        try:
            result = build_hamiltonian(cell, method=args.method)
        except HamiltonianBuildError as exc:
            failures += 1
            print(f"  FAILED {cell.cell_id()}: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                return 1
            from dataclasses import replace

            reports.append(
                ResourceReport.from_cell(
                    replace(cell, skip_reason=f"build failed: {exc}"),
                    pennylane_version=version,
                )
            )
            continue
        report = ResourceReport.from_cell(cell, result, pennylane_version=version)
        report.write_json(args.output_dir)
        reports.append(report)
        frac = report.active_space_fraction or 0.0
        signif = result.n_terms_significant
        noise = "" if signif is None else (
            f"  ({result.n_terms - signif} noise)" if result.n_terms != signif else ""
        )
        core_free = result.coefficient_one_norm_core_free
        core_free_str = "    n/a" if core_free is None else f"{core_free:7.2f}"
        print(
            f"  {cell.cell_id():44s} {result.n_qubits:3d} qubits  "
            f"{signif if signif is not None else result.n_terms:6d} terms{noise}  "
            f"1-norm(core-free) {core_free_str}  {result.build_seconds:6.1f}s  "
            f"({frac:5.1%} of full space)"
        )

    if args.table:
        print(f"\nWrote table: {write_table(reports, args.table)}")
    print(f"\n{len(reports) - failures - sum(1 for c in cells if not c.runnable)} built, "
          f"{sum(1 for c in cells if not c.runnable)} skipped, {failures} failed")
    print(f"Per-cell JSON in {args.output_dir}")
    return 1 if failures and not args.continue_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
