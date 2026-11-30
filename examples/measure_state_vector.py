import numpy as np
from qsim.QuantumCircuit import QuantumCircuit
from qsim.gates import H
from examples.plotting import plot_counts


def print_state(sv):
    for index, amplitude in enumerate(sv.state):
        if not np.isclose(amplitude, 0):
            bits = format(index, f"0{sv.num_qubits}b")
            print(f"  |{bits}>  {amplitude:.3f}")


c = QuantumCircuit(3)
for q in range(3):
    c.add_gate(H, q, "H")

sv = c.apply_circuit()
print("Before measurement:")
print_state(sv)
print()

for run in range(5):
    sv = c.apply_circuit()
    index = sv.measure()
    bits = format(index, "03b")
    print(f"Run {run + 1}: measured |{bits}>, state collapsed to:")
    print_state(sv)

runs = 1000
rng = np.random.default_rng(seed=7)
measured = {}
for _ in range(runs):
    sv = c.apply_circuit()
    sv.rng = rng
    bits = f"|{sv.measure():03b}>"
    measured[bits] = measured.get(bits, 0) + 1

print()
print(f"Repeated {runs} times, every result is about equally likely:")
for index in range(8):
    bits = f"|{index:03b}>"
    print(f"  {bits}  {measured.get(bits, 0)}")

kets = [f"|{index:03b}>" for index in range(8)]
path = plot_counts(measured, f"Measuring the uniform superposition {runs} times",
                   "measure_state_vector.png", xlabels=kets)
print(f"Chart saved to {path}")