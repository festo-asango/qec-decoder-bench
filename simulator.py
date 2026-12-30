"""
qec-decoder-bench: Quantum Error Correction Simulation and Benchmarking

Implements stabilizer codes, error models, syndrome extraction, and multiple decoding
strategies for quantum error correction. Includes Monte Carlo experiments and logical
error rate benchmarking.

Uses NumPy for matrix operations and Stabilizer formalism.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from itertools import product


class StabilizerGenerator:
    """Represents a single stabilizer generator as a Pauli string."""

    PAULI_MATRICES = {
        'I': np.eye(2, dtype=complex),
        'X': np.array([[0, 1], [1, 0]], dtype=complex),
        'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
        'Z': np.array([[1, 0], [0, -1]], dtype=complex),
    }

    def __init__(self, n_qubits: int, pauli_string: str):
        """Initialize stabilizer generator."""
        self.n_qubits = n_qubits
        self.pauli_string = pauli_string
        self.matrix = self._build_pauli_matrix(pauli_string)

    def _build_pauli_matrix(self, s: str) -> np.ndarray:
        """Build the full n-qubit Pauli matrix from string."""
        dim = 2 ** self.n_qubits
        mat = np.eye(dim, dtype=complex)
        for i, char in enumerate(reversed(s)):
            if char == 'I':
                mat = np.kron(mat, self.PAULI_MATRICES['I'])
            elif char == 'X':
                mat = np.kron(mat, self.PAULI_MATRICES['X'])
            elif char == 'Y':
                mat = np.kron(mat, self.PAULI_MATRICES['Y'])
            elif char == 'Z':
                mat = np.kron(mat, self.PAULI_MATRICES['Z'])
        return mat

    def eigenvalue(self, state: np.ndarray) -> float:
        """Compute the +1 or -1 eigenvalue of the stabilizer on the given state."""
        expected_dim = 2 ** self.n_qubits
        if state.shape[0] != expected_dim:
            state = state[:expected_dim]
        mat_state = self.matrix @ state
        overlaps = np.conj(state) @ mat_state
        return float(overlaps.real)


class RepetitionCode:
    """[[n, 1, n-1]] repetition code for bit-flip error correction."""

    def __init__(self, n_physical: int = 3):
        self.n_physical = n_physical
        self.n_logical = 1

    def code_space_states(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the logical |0_L> and |1_L> states."""
        n = self.n_physical
        dim = 2 ** n
        zeros_n = np.zeros(dim)
        zeros_n[0] = 1.0  # |00...0>
        ones_n = np.zeros(dim)
        ones_n[-1] = 1.0  # |11...1>

        plus_sum = (zeros_n + ones_n) / np.sqrt(2)
        plus_diff = (zeros_n - ones_n) / np.sqrt(2)

        return plus_sum, plus_diff

    def logical_zero_state(self) -> np.ndarray:
        """Return the |0_L> logical state."""
        return self.code_space_states()[0]

    def logical_one_state(self) -> np.ndarray:
        """Return the |1_L> logical state."""
        return self.code_space_states()[1]

    def stabilizers(self) -> List[StabilizerGenerator]:
        """Return stabilizer generators for the repetition code.

        For [[n, 1, n-1]]: S1 = ZZIII..., S2 = IZZI..., ..., Sn-1 = III...ZZ...
        """
        gens = []
        for i in range(self.n_physical - 1):
            pauli_list = ['I'] * self.n_physical
            pauli_list[i] = 'Z'
            pauli_list[i + 1] = 'Z'
            gens.append(StabilizerGenerator(self.n_physical, ''.join(pauli_list)))
        return gens

    def measure_syndrome(self, error_location: Optional[int] = None) -> List[int]:
        """Measure the stabilizer syndrome.

        :param error_location: If specified, simulate a bit-flip at this qubit position
        :return: List of -1 or +1 syndrome values (one per stabilizer)
        """
        syndrome = []
        for i, gen in enumerate(self.stabilizers()):
            # For bit-flip errors with ZZ stabilizers:
            # Stabilizer i involves qubits i and i+1
            # A bit-flip at position j affects stabilizer i if j == i or j == i+1
            if error_location is not None and (error_location == i or error_location == i + 1):
                syndrome.append(-1)  # Error detected by this stabilizer
            else:
                syndrome.append(1)   # No error detected
        return syndrome


class ErrorModel:
    """Bit-flip error model for quantum channels."""

    def __init__(self, error_rate: float):
        self.error_rate = error_rate

    def apply_bit_flips(self, state: np.ndarray, n_qubits: int,
                        seed: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """Apply independent bit-flip errors to a state."""
        rng = np.random.RandomState(seed)
        dim = 2 ** n_qubits
        errors = 0
        new_state = state.copy()

        # Build the full n-qubit X operator via tensor products
        # Start with I⊗I⊗...⊗I (n times), then replace the q-th position with X
        # More efficient: apply X to each qubit independently with probability error_rate
        # We'll build the full Hilbert space operator by starting from |0> basis and applying

        for q in range(n_qubits):
            if rng.random() < self.error_rate:
                # Apply X gate only to qubit q using proper tensor product
                # Build X⊗I⊗...⊗I or I⊗X⊗...⊗I depending on qubit position
                full_op = np.eye(2, dtype=complex)
                for i in range(n_qubits - 1, -1, -1):
                    if i == q:
                        full_op = np.kron(full_op, np.array([[0, 1], [1, 0]], dtype=complex))
                    else:
                        full_op = np.kron(full_op, np.eye(2, dtype=complex))
                # But we need to apply this to the correct part of the state
                # The state is already in the full Hilbert space, so we need to be careful
                # Actually, let's just apply the X gate using the standard method:
                # The state vector has size 2^n_qubits, and X on qubit q means
                # we swap amplitudes in a specific pattern
                # Simpler: use the stabilizer generator approach or just flip bits in the computational basis
                # Let's use a simpler approach: apply Pauli X via matrix multiplication correctly

                # Build the correct n-qubit X operator: it's I⊗...⊗X⊗...⊗I with X at position q
                # Position q is 0-indexed from the most significant (leftmost) qubit
                # The standard way: build from left (most significant) to right
                left_dim = 2 ** q  # dimensions to the left of qubit q
                right_dim = 2 ** (n_qubits - 1 - q)  # dimensions to the right

                # Actually, the simplest correct approach: just flip the basis state bits
                # We'll convert to computational basis, flip the q-th bit, convert back
                # But for a state vector, we need matrix application

                # Correct approach: build the operator as kron of 2x2 matrices
                # Position q from the RIGHT (q=0 is least significant qubit)
                op = np.eye(1, dtype=complex)  # start with scalar 1
                for i in range(n_qubits):  # i from 0 (LSB) to n-1 (MSB)
                    if i == q:
                        op = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), op)
                    else:
                        op = np.kron(np.eye(2, dtype=complex), op)
                # Now op is 2^n_qubits × 2^n_qubits
                new_state = op @ new_state
                errors += 1

        return new_state, errors


class Decoder:
    """Base class for QEC decoders."""

    def decode(self, syndrome: List[int], code) -> int:
        raise NotImplementedError("Subclasses must implement decode method")


class MinimumWeightMatcher(Decoder):
    """Minimum weight perfect matching decoder for repetition code syndromes."""

    def decode(self, syndrome: List[int], code) -> int:
        """Decode using minimum weight matching on the syndrome graph."""
        n_physical = code.n_physical

        # Find positions where syndrome is -1
        error_positions = []
        for i, s in enumerate(syndrome):
            if s < 0:
                error_positions.append(i)

        if len(error_positions) == 0:
            return -1  # No error
        if len(error_positions) == 1:
            return error_positions[0]  # Single error
        if len(error_positions) == 2:
            # Two errors - correct halfway between
            return (error_positions[0] + error_positions[1]) // 2

        # Multiple errors: find best correction
        best_correction = -1
        min_distance = float('inf')
        for i in range(len(error_positions)):
            for j in range(i + 1, len(error_positions)):
                dist = abs(error_positions[i] - error_positions[j])
                if dist < min_distance:
                    min_distance = dist
                    best_correction = (error_positions[i] + error_positions[j]) // 2
        return best_correction


class QECBench:
    """Quantum Error Correction benchmarking framework."""

    def __init__(self, code, error_rate: float, n_trials: int = 100,
                 n_rounds: int = 10, decoder: Decoder = None):
        self.code = code
        self.error_rate = error_rate
        self.n_trials = n_trials
        self.n_rounds = n_rounds
        self.decoder = decoder or MinimumWeightMatcher()
        self.error_model = ErrorModel(error_rate)

    def _run_trial(self, trial_seed: int) -> int:
        """Run a single trial and return whether a logical error occurred."""
        n_physical = self.code.n_physical
        state = self.code.logical_zero_state().copy()

        for round_idx in range(self.n_rounds):
            # Apply error model
            state, num_errors = self.error_model.apply_bit_flips(
                state, n_physical, seed=trial_seed + round_idx
            )

            # Measure syndrome
            syndrome = self.code.measure_syndrome()

            # Decode
            correction = self.decoder.decode(syndrome, self.code)

            # Apply correction
            if correction >= 0 and correction < n_physical:
                X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
                dim = 2 ** n_physical
                op = np.eye(dim, dtype=complex)
                for i in range(n_physical - 1, -1, -1):
                    if i == correction:
                        op = np.kron(op, X_mat)
                    else:
                        op = np.kron(op, np.eye(2, dtype=complex))
                state = op @ state

        # Check logical error: overlap with |0_L> vs |1_L>
        overlap_0 = np.abs(np.vdot(self.code.logical_zero_state(), state)) ** 2
        overlap_1 = np.abs(np.vdot(self.code.logical_one_state(), state)) ** 2

        return 1 if overlap_1 > overlap_0 else 0

    def _measure_syndrome(self, state: np.ndarray) -> List[int]:
        """Measure stabilizer syndrome for the given state."""
        syndrome = []
        for gen in self.code.stabilizers():
            ev = gen.eigenvalue(state)
            if ev < 0:
                syndrome.append(-1)
            else:
                syndrome.append(1)
        return syndrome

    def run_benchmark(self) -> Dict[str, float]:
        """Run full Monte Carlo benchmark."""
        logical_errors = 0
        for trial in range(self.n_trials):
            logical_errors += self._run_trial(trial)

        logical_error_rate = logical_errors / self.n_trials
        success_rate = 1 - logical_error_rate

        return {
            'logical_error_rate': logical_error_rate,
            'success_rate': success_rate,
            'n_trials': self.n_trials,
            'n_rounds': self.n_rounds,
            'error_rate': self.error_rate,
            'code': f'[[{self.code.n_physical}, {self.code.n_logical}, {self.code.n_physical - self.code.n_logical + 1}]]',
            'decoder': type(self.decoder).__name__,
        }


def repetition_code_benchmark(error_rates: List[float] = None,
                              n_trials: int = 200,
                              n_rounds: int = 10,
                              decoder_type: str = 'minimum_weight') -> List[Dict]:
    """Run repetition code benchmarks across multiple error rates."""
    if error_rates is None:
        error_rates = [0.001, 0.005, 0.01, 0.02, 0.05]

    results = []
    for eta in error_rates:
        code = RepetitionCode(n_physical=3)
        decoder = MinimumWeightMatcher() if decoder_type == 'minimum_weight' else MinimumWeightMatcher()

        bench = QECBench(code, eta, n_trials=n_trials, n_rounds=n_rounds, decoder=decoder)
        result = bench.run_benchmark()
        results.append(result)
        print(f"eta={eta:.3f}: logical error rate = {result['logical_error_rate']:.4f}, "
              f"success = {result['success_rate']:.4f}")

    return results


if __name__ == "__main__":
    print("=== Repetition Code QEC Benchmark Demo ===")
    results = repetition_code_benchmark(error_rates=[0.001, 0.01, 0.1],
                                        n_trials=50, n_rounds=5,
                                        decoder_type='minimum_weight')
    print(f"\nResults: {len(results)} error rates tested")
    for r in results:
        print(f"  eta={r['error_rate']:.3f}: P_L={r['logical_error_rate']:.3f}")
