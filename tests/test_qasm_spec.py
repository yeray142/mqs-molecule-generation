"""The QASM -> QPUBench CircuitSpec bridge (circuits/qasm.py).

Nothing in the training pipeline calls make_circuit_spec -- the PennyLane path
builds its QNode directly from the layout -- so these tests are what keep the
bridge honest. The invariant that matters is that a spec's `parameters` name
exactly the angles its `serialized` QASM declares as `input float[32]`: if the
two drift apart, a QPUBench backend binds nothing and the circuit silently runs
on defaults.
"""

from __future__ import annotations

import re

import pytest

from mqs_molecule_generation.circuits.ansatz import AnsatzParams, make_ansatz_circuit
from mqs_molecule_generation.circuits.qasm import make_circuit_spec
from mqs_molecule_generation.circuits.readout import readout_pauli_strings


def _declared_inputs(qasm: str) -> list[str]:
    return re.findall(r"^input float\[32\] (\w+);$", qasm, flags=re.MULTILINE)


def _single_pauli(observable) -> str:
    """Spell a one-term, one-qubit observable back as e.g. "Z0"."""
    (term,) = observable.terms
    (op,) = term.pauli_ops
    (qubit,) = term.qubit_indices
    return f"{op.value}{qubit}"


@pytest.mark.parametrize("ansatz_type", ["simple", "bel"])
@pytest.mark.parametrize(("n_qb", "n_l"), [(2, 1), (5, 2), (4, 3)])
class TestParameterBinding:
    def test_spec_parameters_match_the_qasm_declarations(
        self, ansatz_type: str, n_qb: int, n_l: int
    ) -> None:
        qasm, ap = make_ansatz_circuit(n_qb=n_qb, n_l=n_l, ansatz_type=ansatz_type)
        spec = make_circuit_spec(qasm, n_qb, ap)
        assert spec.parameters == _declared_inputs(qasm)

    def test_one_parameter_per_angle(self, ansatz_type: str, n_qb: int, n_l: int) -> None:
        qasm, ap = make_ansatz_circuit(n_qb=n_qb, n_l=n_l, ansatz_type=ansatz_type)
        spec = make_circuit_spec(qasm, n_qb, ap)
        assert len(spec.parameters) == ap.n_angles
        assert len(set(spec.parameters)) == ap.n_angles  # no duplicates


class TestObservables:
    def test_no_observables_by_default(self) -> None:
        qasm, ap = make_ansatz_circuit(n_qb=3, n_l=1, ansatz_type="simple")
        assert make_circuit_spec(qasm, 3, ap).observables == []

    @pytest.mark.parametrize(("readout", "expected_dim"), [("single", 3), ("dual", 6)])
    def test_readout_strings_round_trip(self, readout: str, expected_dim: int) -> None:
        # readout_pauli_strings documents itself as producing "the format
        # make_circuit_spec takes" -- this is that claim, checked.
        qasm, ap = make_ansatz_circuit(n_qb=3, n_l=1, ansatz_type="simple")
        observables = readout_pauli_strings(3, readout)
        spec = make_circuit_spec(qasm, 3, ap, observables=observables)
        assert len(spec.observables) == expected_dim
        assert all(o.num_qubits == 3 for o in spec.observables)
        # Readout order is the latent-coordinate order, so it must survive.
        assert [_single_pauli(o) for o in spec.observables] == observables


class TestSpecShape:
    def test_num_qubits_and_format(self) -> None:
        from qpubench.schemas.primitives import CircuitFormat

        qasm, ap = make_ansatz_circuit(n_qb=4, n_l=2, ansatz_type="bel")
        spec = make_circuit_spec(qasm, 4, ap)
        assert spec.num_qubits == 4
        assert spec.format == CircuitFormat.QASM3
        assert spec.serialized == qasm

    def test_param_prefix_differs_by_ansatz(self) -> None:
        simple = AnsatzParams(n_qb=3, n_l=1, ansatz_type="simple")
        bel = AnsatzParams(n_qb=3, n_l=1, ansatz_type="bel")
        assert all(p.startswith("angle_") for p in simple.param_names)
        assert all(p.startswith("bel_angle_") for p in bel.param_names)
