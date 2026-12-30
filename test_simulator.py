import numpy as np

def test_repetition_code_syndrome():
    from simulator import RepetitionCode, ErrorModel, MinimumWeightMatcher

    # Test 3-qubit repetition code
    code = RepetitionCode(n_physical=3)

    # Test syndrome measurement with no error
    syndrome_no_error = code.measure_syndrome(error_location=None)
    assert len(syndrome_no_error) == 2, f"Expected 2 stabilizers, got {len(syndrome_no_error)}"
    # With no error, both should be +1
    assert all(s == 1 for s in syndrome_no_error), f"Expected all +1, got {syndrome_no_error}"
    print(f"Syndrome (no error): {syndrome_no_error}")

    # Test syndrome measurement with error at position 1
    syndrome_error = code.measure_syndrome(error_location=1)
    assert len(syndrome_error) == 2, f"Expected 2 stabilizers, got {len(syndrome_error)}"
    # Error at position 1 affects stabilizers 0 and 1 (since stabilizer 0 involves qubits 0,1 and stabilizer 1 involves qubits 1,2)
    print(f"Syndrome (error at qubit 1): {syndrome_error}")

    # Test decoder
    decoder = MinimumWeightMatcher()
    correction = decoder.decode(syndrome_error, code)
    print(f"Decoder correction: {correction}")

    # Test error model
    error_model = ErrorModel(error_rate=0.1)
    n_physical = 3
    # Initialize |0_L> state
    zero_L = code.logical_zero_state()
    state = zero_L.copy()

    # Apply error
    corrupted_state, num_errors = error_model.apply_bit_flips(state, n_physical, seed=42)
    print(f"Errors applied: {num_errors}")

    # Measure syndrome on corrupted state
    syndrome_corrupted = code.measure_syndrome()
    correction = decoder.decode(syndrome_corrupted, code)
    print(f"Corrupted syndrome: {syndrome_corrupted}, correction: {correction}")

    print("Repetition code syndrome test passed successfully!")


def test_qec_benchmark():
    from simulator import QECBench, repetition_code_benchmark, MinimumWeightMatcher

    # Small benchmark
    results = repetition_code_benchmark(
        error_rates=[0.01, 0.05],
        n_trials=20,
        n_rounds=5,
        decoder_type='minimum_weight'
    )

    assert len(results) == 2
    for r in results:
        assert 0 <= r['logical_error_rate'] <= 1
        assert 0 <= r['success_rate'] <= 1
        assert r['n_trials'] == 20
        assert r['n_rounds'] == 5

    print(f"Benchmark results: {len(results)} rates tested")
    for r in results:
        print(f"  eta={r['error_rate']:.3f}: P_L={r['logical_error_rate']:.3f}")

    print("QEC benchmark test passed successfully!")


if __name__ == "__main__":
    test_repetition_code_syndrome()
    test_qec_benchmark()
