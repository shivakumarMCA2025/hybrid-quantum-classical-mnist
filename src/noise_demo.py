"""Illustrative noisy-circuit experiment using AerSimulator.

This is a circuit-level demonstration, separate from TorchConnector training.
It does not claim that the trained PyTorch model is automatically executed on noisy hardware.
"""
import argparse
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shots", type=int, default=2048)
    args = p.parse_args()
    n = 2
    fmap = ZZFeatureMap(feature_dimension=n, reps=1)
    ansatz = RealAmplitudes(num_qubits=n, reps=2)
    qc = QuantumCircuit(n)
    qc.compose(fmap, inplace=True); qc.compose(ansatz, inplace=True)
    values = [0.4, -0.8] + [0.2] * len(ansatz.parameters)
    bind = dict(zip(list(fmap.parameters) + list(ansatz.parameters), values))
    base = qc.assign_parameters(bind)
    ideal = base.copy(); ideal.measure_all()
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ["h", "rx", "ry", "rz"])
    noise.add_all_qubit_quantum_error(depolarizing_error(0.02, 2), ["cx", "cz"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
    simulator = AerSimulator(noise_model=noise)
    compiled = transpile(ideal, simulator, optimization_level=0)
    counts = simulator.run(compiled, shots=args.shots).result().get_counts()
    z_means = []
    for qubit in range(n):
        mean = 0.0
        for bitstring, count in counts.items():
            # Qiskit displays classical bits in reverse order.
            bit = int(bitstring.replace(" ", "")[::-1][qubit])
            mean += (1 if bit == 0 else -1) * count / args.shots
        z_means.append(mean)
    print("Noisy AerSimulator Z expectation estimates:", np.round(z_means, 4))
    print("Note: this standalone circuit demo is not a noisy evaluation of the trained CNN.")
if __name__ == "__main__":
    main()
