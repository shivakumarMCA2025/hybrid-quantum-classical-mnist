"""Differentiable Qiskit EstimatorQNN wrapped as a PyTorch module."""
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
import torch

def build_quantum_layer(num_qubits=2, reps=1, seed=42):
    feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=reps)
    ansatz = RealAmplitudes(num_qubits=num_qubits, reps=2)
    circuit = QuantumCircuit(num_qubits)
    circuit.compose(feature_map, inplace=True)
    circuit.compose(ansatz, inplace=True)

    # One Z expectation per qubit. Pauli strings follow Qiskit's little-endian convention.
    observables = []
    for qubit in range(num_qubits):
        pauli = ["I"] * num_qubits
        pauli[num_qubits - 1 - qubit] = "Z"
        observables.append(SparsePauliOp.from_list([("".join(pauli), 1.0)]))

    estimator = StatevectorEstimator()
    qnn = EstimatorQNN(
        circuit=circuit,
        observables=observables,
        input_params=list(feature_map.parameters),
        weight_params=list(ansatz.parameters),
        estimator=estimator,
        input_gradients=True,
    )
    if qnn.num_inputs != num_qubits:
        raise RuntimeError(f"Expected {num_qubits} QNN inputs, got {qnn.num_inputs}")
    return TorchConnector(qnn), circuit, qnn

def quantum_parameter_count(model):
    return sum(p.numel() for p in model.quantum.parameters() if p.requires_grad)
