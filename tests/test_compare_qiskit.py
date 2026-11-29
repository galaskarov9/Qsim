"""Compare qsim against Qiskit on fixed gates, random circuits, the QFT and sampling."""
import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")

from qiskit import QuantumCircuit as QiskitCircuit, transpile
from qiskit.circuit import ControlledGate
from qiskit.circuit.library import (
    HGate, XGate, YGate, ZGate, SGate, TGate, PhaseGate, RXGate, RYGate, RZGate, QFTGate,
)
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Operator, Statevector

from qsim.QuantumCircuit import QuantumCircuit
from qsim.state_vector import StateVector
from qsim.gates import H, X, Y, Z, S, T, P, Rx, Ry, Rz
from qsim.algorithms.qft import qft, inverse_qft

# Gates that qsim can run: any 1-qubit gate, any controlled 1-qubit gate, and SWAP.
# CU is left out because its extra phase gamma is not part of its base gate.
BASIS = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "p", "rx", "ry", "rz", "u",
         "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "ccx", "swap"]


def to_qsim(qc, rng=None):
    """Translate a Qiskit circuit into a qsim circuit with the same qubit indices."""
    circuit = QuantumCircuit(qc.num_qubits, rng=rng)
    for instruction in qc.data:
        op = instruction.operation
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        if op.name == "barrier":
            continue
        if op.name == "swap":
            circuit.add_swap_gate(qubits[0], qubits[1])
        elif op.num_qubits == 1:
            circuit.add_gate(Operator(op).data, qubits[0], op.name)
        elif (isinstance(op, ControlledGate)
              and op.base_gate.num_qubits == 1
              and op.ctrl_state == 2 ** op.num_ctrl_qubits - 1):
            circuit.add_gate(Operator(op.base_gate).data, qubits[-1], op.name, controls=qubits[:-1])
        else:
            raise NotImplementedError(f"qsim cannot run gate '{op.name}'")
    return circuit


def assert_same_state(qc):
    expected = Statevector(qc).data
    actual = to_qsim(qc).apply_circuit().state * np.exp(1j * qc.global_phase)
    assert np.allclose(actual, expected, atol=1e-9)


def random_basis_circuit(num_qubits, depth, seed):
    qc = random_circuit(num_qubits, depth, max_operands=min(3, num_qubits), seed=seed)
    return transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=seed)


# --- fixed gates -------------------------------------------------------------

ANGLES = [0.0, 0.3, np.pi / 2, -1.7, np.pi]
SINGLE_QUBIT_CASES = (
    [("H", H, HGate()), ("X", X, XGate()), ("Y", Y, YGate()), ("Z", Z, ZGate()),
     ("S", S, SGate()), ("T", T, TGate())]
    + [(f"P({a:.2f})", P(a), PhaseGate(a)) for a in ANGLES]
    + [(f"Rx({a:.2f})", Rx(a), RXGate(a)) for a in ANGLES]
    + [(f"Ry({a:.2f})", Ry(a), RYGate(a)) for a in ANGLES]
    + [(f"Rz({a:.2f})", Rz(a), RZGate(a)) for a in ANGLES]
)


@pytest.mark.parametrize("name, qsim_gate, qiskit_gate", SINGLE_QUBIT_CASES,
                         ids=[case[0] for case in SINGLE_QUBIT_CASES])
def test_single_qubit_gates_match_qiskit(name, qsim_gate, qiskit_gate):
    assert np.allclose(qsim_gate, Operator(qiskit_gate).data)


# --- random circuits from Qiskit -----------------------------------------------

RANDOM_CASES = [(n, d, s) for n in range(1, 7) for d in (1, 5, 15) for s in range(10)]


@pytest.mark.parametrize("num_qubits, depth, seed", RANDOM_CASES,
                         ids=[f"n{n}-d{d}-s{s}" for n, d, s in RANDOM_CASES])
def test_random_circuit_matches_qiskit(num_qubits, depth, seed):
    assert_same_state(random_basis_circuit(num_qubits, depth, seed))


# --- random circuits from qsim's own gate set, no transpile --------------------

def random_native_circuit(num_qubits, num_gates, seed):
    rng = np.random.default_rng(seed)
    qc = QiskitCircuit(num_qubits)
    one_qubit = ["h", "x", "y", "z", "s", "t", "p", "rx", "ry", "rz"]
    two_qubit = ["cx", "cz", "cp", "swap"]
    for _ in range(num_gates):
        kinds = ["1q"] + (["2q"] if num_qubits >= 2 else []) \
            + (["ccx"] if num_qubits >= 3 else []) + (["mcx"] if num_qubits >= 4 else [])
        kind = rng.choice(kinds)
        if kind == "1q":
            name = rng.choice(one_qubit)
            q = int(rng.integers(num_qubits))
            if name in ("p", "rx", "ry", "rz"):
                getattr(qc, name)(rng.uniform(-np.pi, np.pi), q)
            else:
                getattr(qc, name)(q)
        elif kind == "2q":
            name = rng.choice(two_qubit)
            a, b = (int(q) for q in rng.choice(num_qubits, 2, replace=False))
            if name == "cp":
                qc.cp(rng.uniform(-np.pi, np.pi), a, b)
            else:
                getattr(qc, name)(a, b)
        elif kind == "ccx":
            a, b, c = (int(q) for q in rng.choice(num_qubits, 3, replace=False))
            qc.ccx(a, b, c)
        else:
            qubits = [int(q) for q in rng.choice(num_qubits, 4, replace=False)]
            qc.mcx(qubits[:3], qubits[3])
    return qc


NATIVE_CASES = [(n, s) for n in (1, 2, 3, 5, 7) for s in range(20)]


@pytest.mark.parametrize("num_qubits, seed", NATIVE_CASES,
                         ids=[f"n{n}-s{s}" for n, s in NATIVE_CASES])
def test_random_native_circuit_matches_qiskit(num_qubits, seed):
    assert_same_state(random_native_circuit(num_qubits, 40, seed))


# --- quantum Fourier transform ---------------------------------------------------

def qsim_unitary(num_qubits, build):
    """Full matrix of a qsim circuit: column k is the circuit applied to |k>."""
    dim = 2 ** num_qubits
    columns = []
    for k in range(dim):
        basis_state = np.zeros(dim, dtype=complex)
        basis_state[k] = 1
        circuit = QuantumCircuit(state_vector=StateVector(num_qubits, basis_state))
        build(circuit)
        columns.append(circuit.apply_circuit().state)
    return np.column_stack(columns)


@pytest.mark.parametrize("num_qubits", range(1, 6))
def test_qft_matches_qiskit(num_qubits):
    qubits = list(range(num_qubits))
    actual = qsim_unitary(num_qubits, lambda c: qft(c, qubits))
    assert np.allclose(actual, Operator(QFTGate(num_qubits)).data)


@pytest.mark.parametrize("num_qubits", range(1, 6))
def test_inverse_qft_matches_qiskit(num_qubits):
    qubits = list(range(num_qubits))
    actual = qsim_unitary(num_qubits, lambda c: inverse_qft(c, qubits))
    assert np.allclose(actual, Operator(QFTGate(num_qubits).inverse()).data)


# --- sampling ----------------------------------------------------------------

@pytest.mark.parametrize("num_qubits, depth, seed", [(2, 5, 0), (3, 5, 1), (4, 10, 2), (5, 10, 3)])
def test_sampling_matches_qiskit_probabilities(num_qubits, depth, seed):
    qc = random_basis_circuit(num_qubits, depth, seed)
    shots = 20000
    counts = to_qsim(qc, rng=np.random.default_rng(seed)).sample(shots)
    expected = Statevector(qc).probabilities()
    observed = np.zeros(2 ** num_qubits)
    for bitstring, count in counts.items():
        observed[int(bitstring, 2)] = count / shots
    total_variation = 0.5 * np.sum(np.abs(observed - expected))
    assert total_variation < 0.03
