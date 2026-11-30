import numpy as np
from qsim.QuantumCircuit import QuantumCircuit
from qsim.gates import H, X
from examples.plotting import plot_counts


c = QuantumCircuit(3)
c.add_gate(H, 0, "H")
c.add_gate(X, 1, "CNOT", controls=0)
c.add_gate(X, 2, "CNOT", controls=1)

print(c)
print()

shots = 1000
counts = c.sample(shots)
probabilities = c.apply_circuit().probabilities()

print(f"Results of {shots} shots:")
for index, p in enumerate(probabilities):
    bits = format(index, "03b")
    count = counts.get(bits, 0)
    print(f"  |{bits}>  count {count:4d}   expected {p:.3f}")

kets = [f"|{index:03b}>" for index in range(len(probabilities))]
ket_counts = {f"|{bits}>": count for bits, count in counts.items()}
path = plot_counts(ket_counts, f"GHZ state: {shots} shots", "sampling.png", xlabels=kets)
print()
print(f"Chart saved to {path}")