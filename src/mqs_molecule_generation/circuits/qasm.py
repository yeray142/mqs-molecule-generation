"""Bridge from this project's QASM to a QPUBench CircuitSpec.

``readout.pauli_strings`` produces the observable strings this takes, and
``ansatz.layout_to_qasm`` the QASM; the parameter names come from the same
``AnsatzParams`` that built the circuit, so a spec's `parameters` always match
the `input float[32]` declarations inside its `serialized` QASM.
"""

from __future__ import annotations

from qpubench.schemas.circuit import CircuitSpec
from qpubench.schemas.primitives import CircuitFormat

from mqs_molecule_generation.circuits.ansatz import AnsatzParams


def make_circuit_spec(
    qasm: str,
    n_qubits: int,
    ansatz_params: AnsatzParams,
    observables: list[str] | None = None,
) -> CircuitSpec:
    """Create a CircuitSpec from QASM and ansatz parameters.

    Args:
        qasm: OpenQASM 3.0 string.
        n_qubits: Number of qubits.
        ansatz_params: AnsatzParams with verified counts.
        observables: Optional list of Pauli observables (e.g. ["Z0", "Z0 Z1"]).

    Returns:
        CircuitSpec ready for QPUBench.
    """
    from qpubench.schemas.observable import Pauli, SparsePauliObservable

    # AnsatzParams owns the naming scheme; ansatz.layout_to_qasm declares the
    # same names as the QASM's `input float[32]` lines, so the two must agree
    # for a spec's parameters to bind to its serialized circuit.
    param_names = ansatz_params.param_names

    # One observable per readout component, in readout order -- that order is
    # the generator's latent-coordinate order (see circuits/readout.py), so it
    # must be preserved, not sorted or deduplicated.
    obs_list: list[SparsePauliObservable] = [
        Pauli(obs_str, num_qubits=n_qubits) for obs_str in observables or []
    ]

    return CircuitSpec(
        num_qubits=n_qubits,
        format=CircuitFormat.QASM3,
        serialized=qasm,
        parameters=param_names,
        observables=obs_list,
    )
